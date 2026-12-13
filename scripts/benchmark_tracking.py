"""Benchmark ball tracking reconstruction methods."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from src.evaluation import (
    evaluate_tracking,
    load_ground_truth
)

from src.extract import extract_tracking_data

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
from src.hybrid import hybrid_reconstruction


def benchmark(data_dir):

    data_dir = Path(data_dir)

    data = extract_tracking_data(
        data_dir / "sample_tracking.json"
    )

    truth_path = data_dir / "ground_truth.json"
    truth = load_ground_truth(truth_path)

    with truth_path.open() as f:
        metadata = json.load(f)

    for key in ("match_id", "fps", "total_frames"):
        if data[key] != metadata[key]:
            raise ValueError(
                f"Ground truth metadata mismatch: {key}"
            )

    # Stage 1: Raw tracking

    start = perf_counter()
    raw = transform_ball_detections(data)
    raw_ms = (perf_counter() - start) * 1000

    # Stage 2: Outlier removal

    start = perf_counter()
    clean = remove_ball_outliers(raw)
    clean_ms = (perf_counter() - start) * 1000

    # Stage 3: Baseline linear interpolation

    start = perf_counter()
    processed = interpolate_ball_gaps(clean)
    linear_ms = (perf_counter() - start) * 1000

    # Stage 4: Extended linear interpolation

    start = perf_counter()

    extended_linear = interpolate_ball_gaps(
        clean,
        max_gap=10
    )

    extended_ms = (perf_counter() - start) * 1000

    # Stage 5: Adaptive linear interpolation

    start = perf_counter()

    adaptive = adaptive_linear(
        clean,
        max_gap=10,
        max_deviation_px=3.0
    )

    adaptive_ms = (perf_counter() - start) * 1000

    # Stage 6: Unguarded cubic spline

    start = perf_counter()

    spline = cubic_spline(
        clean,
        max_gap=10,
        max_disagreement_px=None
    )

    spline_ms = (perf_counter() - start) * 1000

    # Stage 7: Guarded cubic spline

    start = perf_counter()

    guarded_spline = cubic_spline(
        clean,
        max_gap=10,
        max_disagreement_px=3.0
    )

    guarded_ms = (perf_counter() - start) * 1000

    # Stage 8: Standard Kalman reconstruction

    start = perf_counter()

    kalman = kalman_filter(
        clean,
        max_gap=10,
        measurement_std=1.0,
        acceleration_std=1.0
    )

    kalman_ms = (perf_counter() - start) * 1000

    # Stage 9: Uncertainty-guarded Kalman reconstruction

    start = perf_counter()

    guarded_kalman = kalman_filter(
        clean,
        max_gap=10,
        measurement_std=1.0,
        acceleration_std=1.0,
        max_position_std=10.0
    )

    guarded_kalman_ms = (perf_counter() - start) * 1000

    # Stage 10: RTS Kalman smoother

    start = perf_counter()

    smoothed = kalman_smoother(
        clean,
        max_gap=10,
        measurement_std=1.0,
        acceleration_std=1.0
    )

    smoother_ms = (perf_counter() - start) * 1000

    # Stage 11: Uncertainty-guarded RTS smoother

    start = perf_counter()

    guarded_smoother = kalman_smoother(
        clean,
        max_gap=10,
        measurement_std=1.0,
        acceleration_std=1.0,
        max_position_std=3.0
    )

    guarded_smoother_ms = (perf_counter() - start) * 1000

    # Stage 12: Constant-acceleration reconstruction

    start = perf_counter()

    physics = physics_reconstruction(
        clean,
        max_gap=10,
        max_disagreement_px=None
    )

    physics_ms = (perf_counter() - start) * 1000

    # Stage 13: Guarded physics reconstruction

    start = perf_counter()

    guarded_physics = physics_reconstruction(
        clean,
        max_gap=10,
        max_disagreement_px=3.0
    )

    guarded_physics_ms = (perf_counter() - start) * 1000

    # Stage 14: Hybrid reconstruction

    start = perf_counter()

    hybrid = hybrid_reconstruction(
        clean,
        max_gap=10,
        max_agreement_px=3.0
    )

    hybrid_ms = (perf_counter() - start) * 1000

    return {
        "match_id": data["match_id"],

        "raw": {
            **evaluate_tracking(truth, raw),
            "stage_ms": raw_ms,
        },

        "outlier_removed": {
            **evaluate_tracking(
                truth,
                clean,
                cleaned_reference=clean
            ),
            "stage_ms": clean_ms,
        },

        "baseline_linear": {
            **evaluate_tracking(
                truth,
                processed,
                cleaned_reference=clean
            ),
            "stage_ms": linear_ms,
        },

        "extended_linear": {
            **evaluate_tracking(
                truth,
                extended_linear,
                cleaned_reference=clean
            ),
            "stage_ms": extended_ms,
        },

        "adaptive_linear": {
            **evaluate_tracking(
                truth,
                adaptive,
                cleaned_reference=clean
            ),
            "stage_ms": adaptive_ms,
        },

        "cubic_spline": {
            **evaluate_tracking(
                truth,
                spline,
                cleaned_reference=clean
            ),
            "stage_ms": spline_ms,
        },

        "guarded_spline": {
            **evaluate_tracking(
                truth,
                guarded_spline,
                cleaned_reference=clean
            ),
            "stage_ms": guarded_ms,
        },

        "kalman_filter": {
            **evaluate_tracking(
                truth,
                kalman,
                cleaned_reference=clean
            ),
            "stage_ms": kalman_ms,
        },

        "guarded_kalman": {
            **evaluate_tracking(
                truth,
                guarded_kalman,
                cleaned_reference=clean
            ),
            "stage_ms": guarded_kalman_ms,
        },

        "kalman_smoother": {
            **evaluate_tracking(
                truth,
                smoothed,
                cleaned_reference=clean
            ),
            "stage_ms": smoother_ms,
        },

        "guarded_smoother": {
            **evaluate_tracking(
                truth,
                guarded_smoother,
                cleaned_reference=clean
            ),
            "stage_ms": guarded_smoother_ms,
        },

        "physics_reconstruction": {
            **evaluate_tracking(
                truth,
                physics,
                cleaned_reference=clean
            ),
            "stage_ms": physics_ms,
        },

        "guarded_physics": {
            **evaluate_tracking(
                truth,
                guarded_physics,
                cleaned_reference=clean
            ),
            "stage_ms": guarded_physics_ms,
        },

        "hybrid": {
            **evaluate_tracking(
                truth,
                hybrid,
                cleaned_reference=clean
            ),
            "stage_ms": hybrid_ms,

            "method_counts": {
                name: int(count)
                for name, count in hybrid.loc[
                    hybrid["interpolated"],
                    "reconstruction_method"
                ].value_counts().items()
            },
        },

        "outlier_frames": clean.loc[
            clean["outlier"], "frame"
        ].tolist(),
    }


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--data-dir",
        default="public_sample"
    )

    args = parser.parse_args()

    results = benchmark(args.data_dir)

    print(json.dumps(
        results,
        indent=2,
        allow_nan=False
    ))


if __name__ == "__main__":
    main()