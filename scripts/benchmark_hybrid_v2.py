"""Compare hybrid generations and isolate the motion gate."""

import argparse
import numpy as np

from scripts import benchmark_noise

from src.physics import physics_reconstruction
from src.hybrid import hybrid_reconstruction
from src.hybrid_v2 import hybrid_reconstruction_v2


def run(trials=30, seed=20261203, tolerance=3):

    previous = benchmark_noise.METHODS

    benchmark_noise.METHODS = {

        "guarded_physics": physics_reconstruction,

        "hybrid_v1": hybrid_reconstruction,

        "v2_no_motion_gate": lambda df:
            hybrid_reconstruction_v2(
                df,
                motion_gate=False
            ),

        "hybrid_v2": hybrid_reconstruction_v2
    }

    try:
        benchmark_noise.run(
            trials,
            seed,
            tolerance
        )

    finally:
        benchmark_noise.METHODS = previous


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
