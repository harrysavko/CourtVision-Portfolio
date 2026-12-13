"""Evaluate the incremental effect of hidden-event reconstruction."""

import argparse
import numpy as np

from scripts.benchmark_stress import (
    SCENARIOS, XY, make_case,
    score, merge, empty
)

from scripts.benchmark_noise import print_results

from src.outliers import remove_ball_outliers_burst
from src.hybrid_v2 import hybrid_reconstruction_v2
from src.hybrid_v3 import hybrid_reconstruction_v3


def valid(df):

    return np.isfinite(
        df[XY].to_numpy(dtype=float)
    ).all(axis=1)


def run(trials=30, seed=20261203, tolerance=3):

    overall = {
        "hybrid_v2": empty(),
        "hybrid_v3": empty(),
        "new_events_only": empty()
    }

    scenarios = {}

    seeds = np.random.SeedSequence(seed).spawn(
        len(SCENARIOS)*trials
    )

    for i, scenario in enumerate(SCENARIOS):

        totals = {
            name: empty()
            for name in overall
        }

        for j in range(trials):

            truth, raw, missing, injected = make_case(
                scenario,
                seeds[i*trials+j]
            )

            clean = remove_ball_outliers_burst(raw)

            target = ~valid(clean)

            v2 = hybrid_reconstruction_v2(clean)

            v3 = hybrid_reconstruction_v3(clean)

            v2_valid = valid(v2)
            v3_valid = valid(v3)

            # V3 must never remove an accepted V2 position.
            assert not (
                v2_valid & ~v3_valid
            ).any()

            # V3 must never change an accepted V2 position.
            np.testing.assert_array_equal(
                v2.loc[v2_valid, XY].to_numpy(),
                v3.loc[v2_valid, XY].to_numpy()
            )

            eligible = (
                v2["reconstruction_reason"]
                .eq("possible_abrupt_motion")
                .to_numpy()
            )

            added = ~v2_valid & v3_valid

            assert not (
                added & ~eligible
            ).any()

            comparisons = {

                "hybrid_v2": (
                    v2, target
                ),

                "hybrid_v3": (
                    v3, target
                ),

                "new_events_only": (
                    v3, eligible
                )
            }

            for name, (prediction, mask) in (
                comparisons.items()
            ):

                stats = score(
                    truth,
                    prediction,
                    mask,
                    tolerance
                )

                merge(totals[name], stats)
                merge(overall[name], stats)

        scenarios[scenario] = totals

        print(
            f"Completed scenario: {scenario}",
            flush=True
        )

    # Avoid division by zero in the existing table printer.
    overall = {
        name: stats
        for name, stats in overall.items()
        if stats["targets"] > 0
    }

    for scenario in scenarios:

        scenarios[scenario] = {
            name: stats
            for name, stats in scenarios[scenario].items()
            if stats["targets"] > 0
        }

    print(
        f"\nEVENT BENCHMARK: "
        f"{len(SCENARIOS)*trials} trajectories"
    )

    print(f"Seed: {seed}")
    print(f"Tolerance: {tolerance:g} px")

    print_results(
        "OVERALL",
        {"all scenarios": overall}
    )

    print_results(
        "BY SCENARIO",
        scenarios
    )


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
