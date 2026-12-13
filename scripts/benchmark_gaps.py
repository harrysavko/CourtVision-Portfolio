"""Compare reconstruction algorithms on individual missing segments."""

import argparse
import json
from pathlib import Path

import numpy as np

from src.extract import extract_tracking_data
from src.evaluation import load_ground_truth, evaluate_tracking

from src.transform import (
    transform_ball_detections,
    remove_ball_outliers,
    interpolate_ball_gaps,
)

from src.reconstruction import adaptive_linear
from src.spline import cubic_spline
from src.kalman import kalman_filter
from src.kalman_smoother import kalman_smoother
from src.physics import physics_reconstruction

XY = ["ball_x", "ball_y"]


def find_gaps(clean):

    valid = np.isfinite(
        clean[XY].to_numpy(dtype=float)
    ).all(axis=1)

    missing = np.sort(
        clean.loc[~valid, "frame"].to_numpy()
    )

    return [
        gap.tolist()
        for gap in np.split(
            missing,
            np.flatnonzero(np.diff(missing) != 1) + 1
        )
        if len(gap)
    ]


def score_frames(truth, prediction, frames):

    actual = truth.loc[
        truth["frame"].isin(frames)
    ]

    predicted = prediction.loc[
        prediction["frame"].isin(frames)
    ]

    return evaluate_tracking(actual, predicted)


def benchmark_gaps(data_dir):

    data_dir = Path(data_dir)

    data = extract_tracking_data(
        data_dir / "sample_tracking.json"
    )

    truth_path = data_dir / "ground_truth.json"
    truth = load_ground_truth(truth_path)

    metadata = json.loads(truth_path.read_text())

    for key in ("match_id", "fps", "total_frames"):

        if data[key] != metadata[key]:

            raise ValueError(
                f"Ground truth metadata mismatch: {key}"
            )

    raw = transform_ball_detections(data)
    clean = remove_ball_outliers(raw)

    gaps = find_gaps(clean)

    if not gaps:
        print("No reconstruction targets.")
        return

    methods = {
        "baseline_linear": interpolate_ball_gaps(
            clean, max_gap=3
        ),

        "extended_linear": interpolate_ball_gaps(
            clean, max_gap=10
        ),

        "adaptive_linear": adaptive_linear(
            clean, max_gap=10,
            max_deviation_px=3.0
        ),

        "cubic_spline": cubic_spline(
            clean, max_gap=10,
            max_disagreement_px=None
        ),

        "guarded_spline": cubic_spline(
            clean, max_gap=10,
            max_disagreement_px=3.0
        ),

        "kalman_filter": kalman_filter(
            clean, max_gap=10,
            measurement_std=1.0,
            acceleration_std=1.0
        ),

        "guarded_kalman": kalman_filter(
            clean, max_gap=10,
            measurement_std=1.0,
            acceleration_std=1.0,
            max_position_std=10.0
        ),

        "kalman_smoother": kalman_smoother(
            clean, max_gap=10,
            measurement_std=1.0,
            acceleration_std=1.0
        ),

        "guarded_smoother": kalman_smoother(
            clean, max_gap=10,
            measurement_std=1.0,
            acceleration_std=1.0,
            max_position_std=3.0
        ),

        "physics_reconstruction": physics_reconstruction(
            clean, max_gap=10,
            max_disagreement_px=None
        ),

        "guarded_physics": physics_reconstruction(
            clean, max_gap=10,
            max_disagreement_px=3.0
        ),
    }

    common = {
        frame for gap in gaps for frame in gap
    }

    for prediction in methods.values():

        valid = np.isfinite(
            prediction[XY].to_numpy(dtype=float)
        ).all(axis=1)

        recovered = set(
            prediction.loc[valid, "frame"]
        )

        common &= recovered

    common = sorted(common)

    # Identify the individual reconstruction targets.

    print("\nRECONSTRUCTION GAPS")

    for i, gap in enumerate(gaps, start=1):

        print(
            f"Gap {i}: frames {gap[0]}-{gap[-1]}"
            f" ({len(gap)} frames)"
        )

    # Compare every method on each missing segment.

    print("\nPER-GAP RMSE (pixels)")
    print("Each cell: RMSE [recovered/total]\n")

    header = f"{'Method':25}"

    for i in range(len(gaps)):
        header += f"{'Gap ' + str(i+1):>18}"

    print(header)
    print("-" * len(header))

    for name, prediction in methods.items():

        row = f"{name:25}"

        for gap in gaps:

            r = score_frames(
                truth, prediction, gap
            )

            error = r["rmse_px"]

            value = (
                f"{error:.4f}"
                if error is not None
                else "N/A"
            )

            cell = (
                f"{value} "
                f"[{r['usable_frames']}/{len(gap)}]"
            )

            row += f"{cell:>18}"

        print(row)

    # Compare methods on identical recovered frames.

    print("\nCOMMON-FRAME COMPARISON")
    print("Frames:", common)

    if common:

        scores = []

        for name, prediction in methods.items():

            r = score_frames(
                truth, prediction, common
            )

            scores.append((
                name,
                r["rmse_px"],
                r["max_error_px"]
            ))

        print()
        print(
            f"{'Method':25}"
            f"{'RMSE':>12}"
            f"{'Max error':>14}"
        )

        print("-" * 51)

        for name, rmse, maximum in sorted(
            scores, key=lambda row: row[1]
        ):

            print(
                f"{name:25}"
                f"{rmse:12.4f}"
                f"{maximum:14.4f}"
            )

    else:

        print(
            "No reconstruction frames shared "
            "by every method."
        )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--data-dir",
        default="public_sample"
    )

    args = parser.parse_args()

    benchmark_gaps(args.data_dir)
