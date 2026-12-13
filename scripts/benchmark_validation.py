"""Independent validation of CourtVision preprocessing and reconstruction."""

import argparse
from collections import Counter

import numpy as np
import pandas as pd

from scripts.benchmark_stress import (
    SCENARIOS,
    XY,
    make_case,
    score,
    merge,
    empty
)

from scripts.benchmark_preprocessing import (
    rejection_counts,
    print_detection,
    print_metrics
)

from scripts.benchmark_noise import print_results

from src.transform import remove_ball_outliers
from src.outliers import remove_ball_outliers_burst
from src.hybrid import hybrid_reconstruction
from src.hybrid_v2 import hybrid_reconstruction_v2
from src.physics import physics_reconstruction


INDEPENDENT_SCENARIOS = (
    "smooth_variable",
    "moderate_noise",
    "high_noise",
    "hidden_bounce",
    "hidden_contact",
    "visible_event",
    "long_boundary",
    "false_bursts",
    "mixed"
)


def make_independent_case(scenario, seed):
    """Generate unfamiliar trajectories and corruption patterns."""

    rng = np.random.default_rng(seed)

    n = 120
    t = np.arange(n, dtype=float)

    # Variable horizontal velocity and acceleration.

    x = (
        200
        + rng.uniform(3, 8)*t
        + rng.uniform(-0.012, 0.018)*t**2
    )

    # Smooth but nonconstant vertical acceleration.

    y = (
        400
        + rng.uniform(30, 85)*np.sin(
            t/rng.uniform(12, 24)
            + rng.uniform(-2, 2)
        )
        + rng.uniform(-0.003, 0.006)*t**2
    )

    event = int(rng.integers(57, 79))

    event_kind = None

    if scenario == "hidden_bounce":
        event_kind = "bounce"

    elif scenario == "hidden_contact":
        event_kind = "contact"

    elif scenario in ("visible_event", "mixed"):
        event_kind = rng.choice(
            ["bounce", "contact"]
        )

    if event_kind == "bounce":

        d = t-event

        incoming = rng.uniform(6, 15)
        outgoing = rng.uniform(4, 11)

        y = (
            600
            + np.where(
                d < 0,
                incoming*d,
                -outgoing*d
            )
            + rng.uniform(0, 0.025)*d**2
        )

    elif event_kind == "contact":

        x -= rng.uniform(10, 23)*np.maximum(
            t-event, 0
        )

        y += rng.uniform(-7, 7)*np.maximum(
            t-event, 0
        )

    truth = pd.DataFrame({
        "frame": t.astype(int),
        "ball_x": x,
        "ball_y": y
    })

    raw = truth.copy(deep=True)

    # Noise varies between trajectories.

    if scenario == "smooth_variable":

        sigma = rng.uniform(0, 0.25)

    elif scenario == "high_noise":

        sigma = rng.uniform(2, 4)

    else:

        sigma = rng.uniform(0.4, 1.6)

    noise = rng.normal(
        0, sigma, size=(n, 2)
    )

    # Mixed trajectories also have nonconstant noise.

    if scenario == "mixed":

        noise[n//2:] *= rng.uniform(1.5, 3)

    raw[XY] = (
        raw[XY].to_numpy() + noise
    )

    missing = np.zeros(n, dtype=bool)

    def add_gap(start, length):

        missing[
            start:min(start+length, n)
        ] = True

    # Random short and medium gaps.

    short_start = int(
        rng.integers(12, 24)
    )

    add_gap(
        short_start,
        int(rng.integers(1, 5))
    )

    add_gap(
        int(rng.integers(32, 44)),
        int(rng.integers(3, 7))
    )

    if scenario in (
        "hidden_bounce",
        "hidden_contact",
        "mixed"
    ):

        # Hide the event at a variable position in the gap.

        length = int(rng.integers(6, 11))

        start = event-int(
            rng.integers(1, length-1)
        )

        add_gap(start, length)

    elif scenario == "long_boundary":

        add_gap(
            int(rng.integers(58, 69)),
            int(rng.integers(12, 23))
        )

        add_gap(
            0, int(rng.integers(2, 7))
        )

        missing[
            -int(rng.integers(2, 7)):
        ] = True

    elif scenario == "visible_event":

        # Keep the abrupt event itself observable.

        add_gap(
            int(rng.integers(91, 101)),
            int(rng.integers(3, 9))
        )

    else:

        add_gap(
            int(rng.integers(62, 85)),
            int(rng.integers(5, 11))
        )

    injected = np.zeros(n, dtype=bool)

    if scenario in ("false_bursts", "mixed"):

        # First burst: adjacent to a missing-data gap.
        # Second and third bursts: random observed regions.

        for burst in range(3):

            length = int(
                rng.integers(1, 8)
            )

            if burst == 0:

                starts = [
                    short_start-length
                ]

            else:

                starts = [
                    start
                    for start in range(
                        3, n-length-2
                    )
                    if not (
                        missing[start:start+length]
                        | injected[start:start+length]
                    ).any()
                ]

            if not starts:
                continue

            start = int(rng.choice(starts))

            positions = np.arange(
                start, start+length
            )

            if (
                missing[positions].any()
                or injected[positions].any()
            ):
                continue

            angle = rng.uniform(
                0, 2*np.pi
            )

            magnitude = rng.uniform(
                35, 260
            )

            offset = magnitude*np.array([
                np.cos(angle),
                np.sin(angle)
            ])

            injected[positions] = True

            raw.loc[positions, XY] = (
                raw.loc[positions, XY].to_numpy()
                + offset
                + rng.normal(
                    0, 2, (length, 2)
                )
            )

    raw.loc[missing, XY] = np.nan

    raw["detected"] = ~missing

    # Verify generator invariants.

    assert not (missing & injected).any()

    assert np.array_equal(
        raw[XY].notna().all(axis=1).to_numpy(),
        ~missing
    )

    assert np.isfinite(
        truth[XY].to_numpy()
    ).all()

    return truth, raw, missing, injected


DETECTORS = {
    "original": remove_ball_outliers,
    "burst": remove_ball_outliers_burst
}


CONFIGURATIONS = {
    "original_v2": (
        "original",
        hybrid_reconstruction_v2
    ),
    "burst_v1": (
        "burst",
        hybrid_reconstruction
    ),
    "burst_physics": (
        "burst",
        physics_reconstruction
    ),
    "burst_v2": (
        "burst",
        hybrid_reconstruction_v2
    )
}


def valid(df):

    return np.isfinite(
        df[XY].to_numpy(dtype=float)
    ).all(axis=1)


def run(suite, trials, seed, tolerance):

    if suite == "heldout":

        scenarios = SCENARIOS
        generator = make_case

    else:

        scenarios = INDEPENDENT_SCENARIOS
        generator = make_independent_case

    seeds = np.random.SeedSequence(seed).spawn(
        len(scenarios)*trials
    )

    detection = {
        name: Counter()
        for name in DETECTORS
    }

    detection_by_scenario = {}

    overall = {
        name: {}
        for name in CONFIGURATIONS
    }

    scenario_results = {}

    for i, scenario in enumerate(scenarios):

        totals = {
            name: empty()
            for name in CONFIGURATIONS
        }

        detection_by_scenario[scenario] = {
            name: Counter()
            for name in DETECTORS
        }

        for j in range(trials):

            truth, raw, missing, injected = generator(
                scenario,
                seeds[i*trials+j]
            )

            cleaned = {}

            # No detector receives ground truth.

            for name, detector in DETECTORS.items():

                clean = detector(
                    raw.copy(deep=True)
                )

                clean_valid = valid(clean)

                assert not (
                    clean_valid & ~valid(raw)
                ).any()

                np.testing.assert_array_equal(
                    clean.loc[clean_valid, XY].to_numpy(),
                    raw.loc[clean_valid, XY].to_numpy()
                )

                counts = rejection_counts(
                    missing,
                    injected,
                    clean_valid
                )

                detection[name].update(counts)

                detection_by_scenario[
                    scenario
                ][name].update(counts)

                cleaned[name] = clean

            # No reconstruction method receives ground truth.

            for name, configuration in (
                CONFIGURATIONS.items()
            ):

                detector_name, method = configuration

                clean = cleaned[detector_name]

                clean_valid = valid(clean)

                prediction = method(
                    clean.copy(deep=True)
                )

                # Reconstruction must preserve observations.

                assert not (
                    clean_valid & ~valid(prediction)
                ).any()

                np.testing.assert_array_equal(
                    prediction.loc[
                        clean_valid, XY
                    ].to_numpy(),
                    clean.loc[
                        clean_valid, XY
                    ].to_numpy()
                )

                categories = {
                    "fixed_repair_targets":
                        missing | injected,

                    "reconstruction_only":
                        ~clean_valid,

                    "original_missing":
                        missing,

                    "retained_false":
                        injected & clean_valid,

                    "original_valid":
                        ~missing & ~injected,

                    "all_frames":
                        np.ones(len(truth), dtype=bool)
                }

                # Ground truth is used only for evaluation.

                for category, target in (
                    categories.items()
                ):

                    stats = score(
                        truth,
                        prediction,
                        target,
                        tolerance
                    )

                    merge(
                        overall[name].setdefault(
                            category, empty()
                        ),
                        stats
                    )

                    if category == "fixed_repair_targets":

                        merge(
                            totals[name], stats
                        )

        scenario_results[scenario] = totals

        print(
            f"Completed: {scenario}",
            flush=True
        )

    print(f"\nVALIDATION SUITE: {suite}")
    print(f"Seed: {seed}")
    print(f"Trajectories: {len(scenarios)*trials}")
    print(f"Tolerance: {tolerance:g} px")

    print("\nOUTLIER DETECTION")

    for name, counts in detection.items():

        print_detection(name, counts)

    print("\nOUTLIER DETECTION BY SCENARIO")

    for scenario, detectors in (
        detection_by_scenario.items()
    ):

        for name, counts in detectors.items():

            print(
                f"{scenario:18} "
                f"{name:10} "
                f"rejected={counts['tp']}/"
                f"{counts['tp']+counts['fn']} "
                f"valid_lost={counts['fp']}/"
                f"{counts['fp']+counts['tn']}"
            )

    print_results(
        "FIXED REPAIR TARGETS BY SCENARIO",
        scenario_results
    )

    fixed = {
        name: results["fixed_repair_targets"]
        for name, results in overall.items()
    }

    print_results(
        "OVERALL COMPARISON",
        {"fixed repair targets": fixed}
    )

    for name, results in overall.items():

        print(f"\n{name.upper()} — DETAILED")

        print_metrics(results)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--suite",
        choices=["heldout", "independent"],
        required=True
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=30
    )

    parser.add_argument(
        "--seed",
        type=int,
        required=True
    )

    parser.add_argument(
        "--tolerance",
        type=float,
        default=3
    )

    args = parser.parse_args()

    if (
        args.trials < 1
        or args.seed < 0
        or not np.isfinite(args.tolerance)
        or args.tolerance <= 0
    ):
        parser.error("Invalid validation parameters")

    run(
        args.suite,
        args.trials,
        args.seed,
        args.tolerance
    )
