"""Repeatable stress tests for CourtVision reconstruction."""

import argparse
import numpy as np
import pandas as pd

XY = ["ball_x", "ball_y"]

SCENARIOS = (
    "smooth",
    "noise_1px",
    "noise_3px",
    "bounce",
    "racket_hit",
    "long_gap",
    "false_detection",
    "edge_gap",
)


def make_case(scenario, seed):

    rng = np.random.default_rng(seed)
    t = np.arange(100, dtype=float)

    # Generate a clean synthetic trajectory.

    x = 300 + rng.uniform(4, 9)*t

    y = 420 + rng.uniform(50, 110)*np.sin(
        t/rng.uniform(10, 19)
        + rng.uniform(-1, 1)
    )

    event = int(rng.integers(67, 73))

    if scenario == "bounce":

        d = t - event

        y = (
            650
            - np.where(d < 0, -9*d, 6*d)
            + 0.02*d**2
        )

    elif scenario == "racket_hit":

        x -= rng.uniform(12, 19)*np.maximum(t-event, 0)
        y += 3*np.maximum(t-event, 0)

    truth = pd.DataFrame({
        "frame": t.astype(int),
        "ball_x": x,
        "ball_y": y
    })

    raw = truth.copy()

    # Add measurement noise.

    noise = {
        "smooth": 0.0,
        "noise_1px": 1.0,
        "noise_3px": 3.0
    }.get(scenario, 1.0)

    raw[XY] = (
        raw[XY].to_numpy()
        + rng.normal(0, noise, (len(t), 2))
    )

    # Introduce missing detections.

    missing = np.zeros(len(t), dtype=bool)

    missing[22:22+int(rng.integers(1, 4))] = True
    missing[42:42+int(rng.integers(3, 6))] = True
    missing[65:75] = True

    if scenario == "long_gap":

        missing[65:75] = False
        missing[60:80] = True

    elif scenario == "edge_gap":

        missing[:4] = True
        missing[-5:] = True

    # Introduce isolated and consecutive false detections.

    outlier = np.zeros(len(t), dtype=bool)

    if scenario == "false_detection":

        outlier[[34, 54, 55]] = True

        raw.loc[outlier, XY] = (
            raw.loc[outlier, XY].to_numpy()
            + [250, -200]
        )

    raw.loc[missing, XY] = np.nan
    raw["detected"] = ~missing

    return truth, raw, missing, outlier


def methods(clean):

    from src.transform import interpolate_ball_gaps
    from src.reconstruction import adaptive_linear
    from src.spline import cubic_spline
    from src.kalman import kalman_filter
    from src.kalman_smoother import kalman_smoother
    from src.physics import physics_reconstruction
    from src.hybrid import hybrid_reconstruction

    return {
        "baseline_linear": interpolate_ball_gaps(
            clean, max_gap=3
        ),

        "extended_linear": interpolate_ball_gaps(
            clean, max_gap=10
        ),

        "adaptive_linear": adaptive_linear(clean),

        "cubic_spline": cubic_spline(
            clean,
            max_disagreement_px=None
        ),

        "guarded_spline": cubic_spline(clean),

        "kalman_filter": kalman_filter(clean),

        "guarded_kalman": kalman_filter(
            clean,
            max_position_std=10
        ),

        "kalman_smoother": kalman_smoother(clean),

        "guarded_smoother": kalman_smoother(
            clean,
            max_position_std=3
        ),

        "physics": physics_reconstruction(
            clean,
            max_disagreement_px=None
        ),

        "guarded_physics": physics_reconstruction(clean),

        "hybrid": hybrid_reconstruction(clean),
    }


def score(truth, prediction, target, tolerance=3.0):

    actual = truth[XY].to_numpy(dtype=float)

    pred = (
        prediction.set_index("frame")
        .reindex(truth["frame"])[XY]
        .to_numpy(dtype=float)
    )

    accepted = target & np.isfinite(pred).all(axis=1)

    errors = np.linalg.norm(
        pred[accepted] - actual[accepted],
        axis=1
    )

    return {
        "targets": int(target.sum()),
        "accepted": len(errors),
        "safe": int((errors <= tolerance).sum()),
        "sse": float(np.sum(errors**2)),
        "max": float(errors.max()) if len(errors) else 0.0,
    }


def merge(total, stats):

    for k in ("targets", "accepted", "safe", "sse"):

        total[k] += stats[k]

    total["max"] = max(total["max"], stats["max"])


def empty():

    return dict(
        targets=0,
        accepted=0,
        safe=0,
        sse=0.0,
        max=0.0
    )


def print_table(results):

    print(
        f"{'Method':22} "
        f"{'Recovery':>9} "
        f"{'Safe/all':>9} "
        f"{'Bad/filled':>11} "
        f"{'RMSE':>9} "
        f"{'Max':>9}"
    )

    for name, r in results.items():

        n = r["targets"]
        a = r["accepted"]
        s = r["safe"]

        bad = (
            f"{100*(a-s)/a:.1f}%"
            if a else "N/A"
        )

        rmse = (
            f"{np.sqrt(r['sse']/a):.3f}"
            if a else "N/A"
        )

        maximum = (
            f"{r['max']:.3f}"
            if a else "N/A"
        )

        print(
            f"{name:22} "
            f"{100*a/n:8.1f}% "
            f"{100*s/n:8.1f}% "
            f"{bad:>11} "
            f"{rmse:>9} "
            f"{maximum:>9}"
        )


def run(trials=30, seed=20261203, tolerance=3.0):

    from src.transform import remove_ball_outliers

    overall = {}
    per_scenario = {}

    rejected = injected = collateral = retained = 0

    seeds = np.random.SeedSequence(seed).spawn(
        len(SCENARIOS)*trials
    )

    for i, scenario in enumerate(SCENARIOS):

        totals = {}

        for j in range(trials):

            truth, raw, missing, outlier = make_case(
                scenario,
                seeds[i*trials+j]
            )

            clean = remove_ball_outliers(raw)

            clean_valid = np.isfinite(
                clean[XY].to_numpy(dtype=float)
            ).all(axis=1)

            injected += int(outlier.sum())

            rejected += int(
                (outlier & ~clean_valid).sum()
            )

            retained += int(
                (~missing & ~outlier).sum()
            )

            collateral += int(
                (~missing & ~outlier & ~clean_valid).sum()
            )

            # Score missing positions, injected false
            # detections and any additional rejected frames.

            target = missing | outlier | ~clean_valid

            for name, prediction in methods(clean).items():

                stats = score(
                    truth,
                    prediction,
                    target,
                    tolerance
                )

                merge(
                    totals.setdefault(name, empty()),
                    stats
                )

                merge(
                    overall.setdefault(name, empty()),
                    stats
                )

        per_scenario[scenario] = totals

    print(
        f"\nSTRESS TEST: {len(SCENARIOS)*trials} trajectories"
        f" | seed={seed} | tolerance={tolerance:g} px"
    )

    print(
        f"Injected false detections rejected: "
        f"{rejected}/{injected}"
    )

    print(
        f"Valid detections incorrectly removed: "
        f"{collateral}/{retained}"
    )

    print("\nALL SCENARIOS (pooled target frames)")

    print_table(overall)

    focus = (
        "baseline_linear",
        "guarded_spline",
        "kalman_smoother",
        "guarded_physics",
        "hybrid"
    )

    for scenario, totals in per_scenario.items():

        print(f"\n{scenario.upper()}")

        print_table({
            k: totals[k] for k in focus
        })


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__)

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

        parser.error(
            "Use positive trials/tolerance "
            "and a nonnegative seed"
        )

    run(args.trials, args.seed, args.tolerance)
