"""Compare outlier detectors independently of reconstruction."""

import argparse
from collections import Counter

import numpy as np

from scripts.benchmark_stress import (
    SCENARIOS,
    XY,
    make_case,
    score,
    merge,
    empty,
)

from src.transform import remove_ball_outliers
from src.outliers import remove_ball_outliers_burst
from src.hybrid import hybrid_reconstruction


DETECTORS = {
    "original": remove_ball_outliers,
    "burst": remove_ball_outliers_burst,
}


def valid_positions(df):
    return np.isfinite(
        df[XY].to_numpy(dtype=float)
    ).all(axis=1)


def percentage(numerator, denominator):
    if denominator == 0:
        return "N/A"

    return f"{100 * numerator / denominator:.2f}%"


def rejection_counts(missing, injected, clean_valid):

    valid_observed = ~missing & ~injected

    return Counter({
        "tp": int((injected & ~clean_valid).sum()),
        "fn": int((injected & clean_valid).sum()),
        "fp": int((valid_observed & ~clean_valid).sum()),
        "tn": int((valid_observed & clean_valid).sum()),
    })


def print_detection(name, counts):

    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]
    tn = counts["tn"]

    print(f"\n{name.upper()}")
    print("-" * 55)

    print(f"False detections injected:   {tp + fn}")
    print(f"False detections rejected:   {tp}")
    print(f"False detections retained:   {fn}")

    print(f"Valid observations:          {tn + fp}")
    print(f"Valid incorrectly rejected: {fp}")

    print(
        "Rejection recall:            "
        + percentage(tp, tp + fn)
    )

    print(
        "Rejection precision:         "
        + percentage(tp, tp + fp)
    )

    print(
        "False rejection rate:        "
        + percentage(fp, fp + tn)
    )

    print(
        "Valid observations preserved:"
        + " " + percentage(tn, tn + fp)
    )


def print_metrics(results):

    print(
        f"{'Category':29} "
        f"{'Targets':>7} "
        f"{'Finite':>7} "
        f"{'Safe/all':>10} "
        f"{'Bad/finite':>11} "
        f"{'RMSE':>9} "
        f"{'Max':>9}"
    )

    for name, stats in results.items():

        n = stats["targets"]
        a = stats["accepted"]
        s = stats["safe"]

        rmse = (
            f"{np.sqrt(stats['sse'] / a):.3f}"
            if a else "N/A"
        )

        maximum = (
            f"{stats['max']:.3f}"
            if a else "N/A"
        )

        safe = percentage(s, n)
        bad = percentage(a - s, a)

        print(
            f"{name:29} "
            f"{n:7d} "
            f"{a:7d} "
            f"{safe:>10} "
            f"{bad:>11} "
            f"{rmse:>9} "
            f"{maximum:>9}"
        )


def run(trials=30, seed=20261203, tolerance=3.0):

    totals = {
        name: Counter()
        for name in DETECTORS
    }

    per_scenario = {
        scenario: {
            name: Counter()
            for name in DETECTORS
        }
        for scenario in SCENARIOS
    }

    metrics = {
        name: {}
        for name in DETECTORS
    }

    seeds = np.random.SeedSequence(seed).spawn(
        len(SCENARIOS) * trials
    )

    for i, scenario in enumerate(SCENARIOS):

        for j in range(trials):

            truth, raw, missing, injected = make_case(
                scenario,
                seeds[i * trials + j]
            )

            for name, detector in DETECTORS.items():

                # Every detector receives identical raw data.
                clean = detector(raw.copy(deep=True))

                clean_valid = valid_positions(clean)
                raw_valid = valid_positions(raw)

                # Preprocessing must never fill missing frames.
                assert not (clean_valid & ~raw_valid).any()

                # Retained observations must remain unchanged.
                np.testing.assert_array_equal(
                    clean.loc[clean_valid, XY].to_numpy(),
                    raw.loc[clean_valid, XY].to_numpy()
                )

                counts = rejection_counts(
                    missing, injected, clean_valid
                )

                totals[name].update(counts)

                per_scenario[scenario][name].update(
                    counts
                )

                rejected_false = (
                    injected & ~clean_valid
                )

                retained_false = (
                    injected & clean_valid
                )

                rejected_valid = (
                    ~missing & ~injected & ~clean_valid
                )

                # Only frames absent after preprocessing
                # are genuine reconstruction targets.
                reconstruction_target = ~clean_valid

                assert np.array_equal(
                    reconstruction_target,
                    missing | rejected_false | rejected_valid
                )

                prediction = hybrid_reconstruction(
                    clean.copy(deep=True)
                )

                # Ground truth is used only below, for scoring.
                categories = {
                    "retained_false_before": (
                        clean, retained_false
                    ),

                    "reconstruction_only": (
                        prediction, reconstruction_target
                    ),

                    "original_missing": (
                        prediction, missing
                    ),

                    "rejected_false_repair": (
                        prediction, rejected_false
                    ),

                    "rejected_valid_repair": (
                        prediction, rejected_valid
                    ),

                    "retained_false_after": (
                        prediction, retained_false
                    ),

                    "fixed_repair_targets": (
                        prediction, missing | injected
                    ),

                    "original_valid_frames": (
                        prediction, ~missing & ~injected
                    ),

                    "all_frames": (
                        prediction,
                        np.ones(len(truth), dtype=bool)
                    ),
                }

                for category, (result, target) in (
                    categories.items()
                ):

                    stats = score(
                        truth,
                        result,
                        target,
                        tolerance
                    )

                    merge(
                        metrics[name].setdefault(
                            category, empty()
                        ),
                        stats
                    )

        print(f"Completed scenario: {scenario}", flush=True)

    print("\nPREPROCESSING COMPARISON")
    print(f"Trajectories: {len(SCENARIOS) * trials}")
    print(f"Seed: {seed}")
    print(f"Tolerance: {tolerance:g} px")

    for name, counts in totals.items():
        print_detection(name, counts)

    print("\nREJECTION BY SCENARIO")

    print(
        f"{'Scenario':18} "
        f"{'Detector':10} "
        f"{'False removed':>15} "
        f"{'False retained':>15} "
        f"{'Valid lost':>11}"
    )

    for scenario, results in per_scenario.items():

        for name, counts in results.items():

            removed = (
                f"{counts['tp']}/"
                f"{counts['tp'] + counts['fn']}"
            )

            lost = (
                f"{counts['fp']}/"
                f"{counts['fp'] + counts['tn']}"
            )

            print(
                f"{scenario:18} "
                f"{name:10} "
                f"{removed:>15} "
                f"{counts['fn']:15d} "
                f"{lost:>11}"
            )

    for name, results in metrics.items():

        print(f"\n{name.upper()} + HYBRID")
        print_metrics(results)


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
        "--tolerance", type=float, default=3.0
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
