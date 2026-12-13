"""Compare preprocessing generations using fixed reconstruction."""

import argparse
import numpy as np

from scripts import benchmark_validation

from src.transform import remove_ball_outliers
from src.outliers import remove_ball_outliers_burst
from src.outliers_v2 import remove_ball_outliers_v2
from src.hybrid_v2 import hybrid_reconstruction_v2


def run(suite, trials, seed, tolerance):

    previous_detectors = (
        benchmark_validation.DETECTORS
    )

    previous_configs = (
        benchmark_validation.CONFIGURATIONS
    )

    benchmark_validation.DETECTORS = {

        "original":
            remove_ball_outliers,

        "burst":
            remove_ball_outliers_burst,

        "gap_aware":
            remove_ball_outliers_v2
    }

    benchmark_validation.CONFIGURATIONS = {

        "original_v2": (
            "original",
            hybrid_reconstruction_v2
        ),

        "burst_v2": (
            "burst",
            hybrid_reconstruction_v2
        ),

        "gap_aware_v2": (
            "gap_aware",
            hybrid_reconstruction_v2
        )
    }

    try:

        benchmark_validation.run(
            suite,
            trials,
            seed,
            tolerance
        )

    finally:

        benchmark_validation.DETECTORS = (
            previous_detectors
        )

        benchmark_validation.CONFIGURATIONS = (
            previous_configs
        )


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
        parser.error("Invalid parameters")

    run(
        args.suite,
        args.trials,
        args.seed,
        args.tolerance
    )
