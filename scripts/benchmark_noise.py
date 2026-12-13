"""Diagnose reconstruction performance by observable gap characteristics."""

import argparse

import numpy as np

from scripts.benchmark_stress import (
    SCENARIOS, XY, make_case, score, merge, empty
)

from src.outliers import remove_ball_outliers_burst
from src.reconstruction import adaptive_linear
from src.spline import cubic_spline
from src.kalman_smoother import kalman_smoother
from src.physics import physics_reconstruction
from src.hybrid import hybrid_reconstruction


def estimate_noise(clean, start, end, window=12):
    """Estimate local per-coordinate noise without ground truth.

    start is inclusive and end is exclusive.
    Never calculate second differences across missing frames.
    """

    xy = clean[XY].to_numpy(dtype=float)
    frames = clean["frame"].to_numpy()

    differences = []

    for left, right in (
        (max(0, start-window), start),
        (end, min(len(clean), end+window))
    ):

        for i in range(left+1, right-1):

            points = xy[i-1:i+2]

            if not np.isfinite(points).all():
                continue

            if not np.all(
                np.diff(frames[i-1:i+2]) == 1
            ):
                continue

            differences.append(
                points[2] - 2*points[1] + points[0]
            )

    if len(differences) < 6:
        return np.nan

    d = np.asarray(differences)

    median = np.median(d, axis=0)

    mad = np.median(
        np.abs(d-median), axis=0
    )

    sigma = mad / (
        0.67448975 * np.sqrt(6)
    )

    return float(np.sqrt(np.mean(sigma**2)))


def noise_group(noise):

    if not np.isfinite(noise):
        return "unknown"

    if noise < 0.75:
        return "low"

    if noise < 1.75:
        return "moderate"

    return "high"


def gap_group(start, end, n):

    if start == 0 or end == n:
        return "boundary"

    length = end-start

    if length <= 3:
        return "01-03 frames"

    if length <= 5:
        return "04-05 frames"

    if length <= 10:
        return "06-10 frames"

    return "11+ frames"


METHODS = {
    "adaptive_linear": adaptive_linear,
    "guarded_spline": cubic_spline,
    "kalman_smoother": kalman_smoother,
    "physics": lambda df: physics_reconstruction(
        df, max_disagreement_px=None
    ),
    "guarded_physics": physics_reconstruction,
    "hybrid": hybrid_reconstruction,
}


def print_results(title, results):

    print(f"\n{title}")

    for group, methods in results.items():

        print(f"\n{group.upper()}")

        print(
            f"{'Method':20} "
            f"{'Targets':>7} "
            f"{'Filled':>7} "
            f"{'Recovery':>9} "
            f"{'Safe/all':>9} "
            f"{'Bad/filled':>11} "
            f"{'RMSE':>8} "
            f"{'Max':>8}"
        )

        for name, r in methods.items():

            n = r["targets"]
            a = r["accepted"]
            s = r["safe"]

            rmse = (
                f"{np.sqrt(r['sse']/a):.3f}"
                if a else "N/A"
            )

            maximum = (
                f"{r['max']:.3f}"
                if a else "N/A"
            )

            bad = (
                f"{100*(a-s)/a:.1f}%"
                if a else "N/A"
            )

            print(
                f"{name:20} "
                f"{n:7d} "
                f"{a:7d} "
                f"{100*a/n:8.1f}% "
                f"{100*s/n:8.1f}% "
                f"{bad:>11} "
                f"{rmse:>8} "
                f"{maximum:>8}"
            )


def run(trials=30, seed=20261203, tolerance=3):

    by_noise = {}
    by_length = {}
    by_scenario = {}
    overall = {}

    estimates = {
        scenario: []
        for scenario in SCENARIOS
    }

    seeds = np.random.SeedSequence(seed).spawn(
        len(SCENARIOS)*trials
    )

    for i, scenario in enumerate(SCENARIOS):

        for j in range(trials):

            truth, raw, missing, injected = make_case(
                scenario, seeds[i*trials+j]
            )

            clean = remove_ball_outliers_burst(raw)

            valid = np.isfinite(
                clean[XY].to_numpy(dtype=float)
            ).all(axis=1)

            predictions = {
                name: method(clean.copy(deep=True))
                for name, method in METHODS.items()
            }

            missing_indices = np.flatnonzero(~valid)

            if not len(missing_indices):
                continue

            gaps = np.split(
                missing_indices,
                np.flatnonzero(
                    np.diff(missing_indices) != 1
                ) + 1
            )

            for gap in gaps:

                start = int(gap[0])
                end = int(gap[-1])+1

                noise = estimate_noise(
                    clean, start, end
                )

                estimates[scenario].append(noise)

                noise_label = noise_group(noise)

                length_label = gap_group(
                    start, end, len(clean)
                )

                target = np.zeros(
                    len(clean), dtype=bool
                )

                target[gap] = True

                for name, prediction in predictions.items():

                    stats = score(
                        truth,
                        prediction,
                        target,
                        tolerance
                    )

                    merge(
                        overall.setdefault(name, empty()),
                        stats
                    )

                    for result, group in (
                        (by_noise, noise_label),
                        (by_length, length_label),
                        (by_scenario, scenario)
                    ):

                        merge(
                            result.setdefault(
                                group, {}
                            ).setdefault(
                                name, empty()
                            ),
                            stats
                        )

        print(
            f"Completed scenario: {scenario}",
            flush=True
        )

    print(
        f"\nNOISE BENCHMARK: "
        f"{len(SCENARIOS)*trials} trajectories"
    )

    print(f"Seed: {seed}")
    print(f"Tolerance: {tolerance:g} px")

    print("\nESTIMATED NOISE BY SCENARIO")

    for scenario, values in estimates.items():

        values = np.asarray(values)
        finite = values[np.isfinite(values)]

        median = (
            f"{np.median(finite):.3f} px"
            if len(finite) else "N/A"
        )

        print(
            f"{scenario:18} "
            f"median={median:>10} "
            f"estimated={len(finite)}/{len(values)}"
        )

    print_results(
        "OVERALL",
        {"all reconstruction targets": overall}
    )

    print_results("BY ESTIMATED NOISE", by_noise)

    print_results("BY GAP LENGTH", by_length)

    print_results("BY SCENARIO", by_scenario)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--trials", type=int, default=30
    )

    parser.add_argument(
        "--seed", type=int, default=20261203
    )

    parser.add_argument(
        "--tolerance", type=float, default=3
    )

    args = parser.parse_args()

    if (
        args.trials < 1
        or args.seed < 0
        or not np.isfinite(args.tolerance)
        or args.tolerance <= 0
    ):
        parser.error("Invalid benchmark parameters")

    run(
        args.trials,
        args.seed,
        args.tolerance
    )
