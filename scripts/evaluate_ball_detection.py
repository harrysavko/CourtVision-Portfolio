"""Evaluate saved YOLO predictions against manual annotations."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.extract import extract_tracking_data
from src.transform import transform_ball_detections

from scripts.benchmark_real import (
    validate_annotations,
    extract_positions
)


def percent(n, d):
    return 100 * n / d if d else float("nan")


def evaluate(name, positions, truth, visible,
             uncertain, raw, not_visible):

    available = np.isfinite(positions).all(axis=1)
    raw_available = np.isfinite(raw).all(axis=1)

    comparable = visible & available

    errors = np.linalg.norm(
        positions - truth, axis=1
    )

    raw_errors = np.linalg.norm(
        raw - truth, axis=1
    )

    selected = errors[comparable]

    recovered = visible & available & ~raw_available

    previously_correct = (
        visible & raw_available & (raw_errors <= 10)
    )

    correct_5 = comparable & (errors <= 5)
    correct_10 = comparable & (errors <= 10)
    incorrect_10 = comparable & (errors > 10)

    lost_correct = previously_correct & ~correct_10

    metrics = {
        "method": name,
        "detections": int(available.sum()),
        "coverage_pct": percent(
            available.sum(), len(available)
        ),
        "rmse_px": (
            float(np.sqrt(np.mean(selected ** 2)))
            if len(selected) else float("nan")
        ),
        "max_error_px": (
            float(selected.max())
            if len(selected) else float("nan")
        ),
        "precision_5_pct": percent(
            correct_5.sum(), comparable.sum()
        ),
        "recall_5_pct": percent(
            correct_5.sum(), visible.sum()
        ),
        "precision_10_pct": percent(
            correct_10.sum(), comparable.sum()
        ),
        "recall_10_pct": percent(
            correct_10.sum(), visible.sum()
        ),
        "correct_10": int(correct_10.sum()),
        "incorrect_10": int(incorrect_10.sum()),
        "missing_visible": int(
            (visible & ~available).sum()
        ),
        "new_detections": int(recovered.sum()),
        "new_correct_10": int(
            (recovered & correct_10).sum()
        ),
        "new_incorrect_10": int(
            (recovered & incorrect_10).sum()
        ),
        "lost_correct_10": int(lost_correct.sum()),
        "not_visible_predictions": int(
            (available & not_visible).sum()
        ),
        "uncertain_predictions": int(
            (available & uncertain).sum()
        )
    }

    return metrics


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "experiments", nargs="+", type=Path
    )

    parser.add_argument("--save", type=Path)

    args = parser.parse_args()

    if args.save and args.save.exists():
        raise FileExistsError(args.save)

    data = extract_tracking_data(
        "data/sample_tracking.json"
    )

    total = data["total_frames"]

    raw_df = transform_ball_detections(data)

    raw = extract_positions(
        raw_df, total, "cached_raw"
    )

    # Load only previously generated predictions.
    experiments = []

    for directory in args.experiments:

        with (directory / "metadata.json").open() as f:
            meta = json.load(f)

        df = pd.read_csv(
            directory / "frame_detections.csv"
        ).sort_values("frame")

        if meta["frames_processed"] != total:
            raise ValueError(
                f"Incomplete experiment: {directory}"
            )

        if (
            meta["width"] != data["width"]
            or meta["height"] != data["height"]
            or not np.isclose(meta["fps"], data["fps"])
        ):
            raise ValueError("Video metadata mismatch")

        if len(df) != total:
            raise ValueError("Invalid frame count")

        if df["frame"].tolist() != list(range(total)):
            raise ValueError("Invalid frame indices")

        expected_time = np.arange(total) / data["fps"]

        if not np.allclose(
            df["timestamp"], expected_time,
            atol=0.001, rtol=0
        ):
            raise ValueError("Timestamp mismatch")

        experiments.append((directory, meta, df))

    print("All saved predictions loaded.")

    # Ground truth is accessed only for evaluation.
    annotations = validate_annotations(
        total, data["width"], data["height"]
    )

    truth = annotations[
        ["ball_x", "ball_y"]
    ].to_numpy(dtype=float)

    visible = annotations["status"].eq(
        "visible"
    ).to_numpy()

    uncertain = annotations["status"].eq(
        "uncertain"
    ).to_numpy()

    not_visible = annotations["status"].eq(
        "not_visible"
    ).to_numpy()

    digest = annotations["video_sha256"].iloc[0]

    rows = [
        evaluate(
            "cached_raw", raw, truth, visible,
            uncertain, raw, not_visible
        )
    ]

    print("\n=== GROUND TRUTH ===")
    print(annotations["status"].value_counts().to_string())

    for directory, meta, df in experiments:

        if meta["video_sha256"] != digest:
            raise ValueError(
                f"Video fingerprint mismatch: {directory}"
            )

        print(f"\n=== {directory.name.upper()} ===")

        print("Confidence:", meta["confidence"])
        print("Image size:", meta["effective_imgsz"])
        print("Device:", meta["effective_device"])

        print(
            "Frames with multiple candidates:",
            int((df["candidate_count"] > 1).sum())
        )

        print(
            "Total candidate boxes:",
            int(df["candidate_count"].sum())
        )

        print(
            "Wall seconds:",
            round(meta["wall_seconds"], 3)
        )

        print(
            "Median inference ms:",
            round(df["inference_ms"].median(), 3)
        )

        for method in ["legacy", "top"]:

            positions = df[
                [f"{method}_x", f"{method}_y"]
            ].to_numpy(dtype=float)

            if np.isinf(positions).any():
                raise ValueError("Infinite coordinates")

            if not (
                np.isfinite(positions).all(axis=1)
                | np.isnan(positions).all(axis=1)
            ).all():
                raise ValueError("Partial coordinates")

            metrics = evaluate(
                f"{directory.name}_{method}",
                positions, truth, visible,
                uncertain, raw, not_visible
            )

            available = np.isfinite(
                positions
            ).all(axis=1)

            raw_available = np.isfinite(
                raw
            ).all(axis=1)

            common = available & raw_available

            identical = common & np.isclose(
                positions, raw,
                atol=0.001, rtol=0
            ).all(axis=1)

            metrics.update({
                "shared_raw_frames": int(common.sum()),
                "identical_raw_positions": int(
                    identical.sum()
                ),
                "confidence": meta["confidence"],
                "imgsz": str(meta["effective_imgsz"]),
                "device": meta["effective_device"],
                "wall_seconds": meta["wall_seconds"],
                "median_inference_ms": float(
                    df["inference_ms"].median()
                ),
                "warm_median_inference_ms": float(
                    df["inference_ms"].iloc[1:].median()
                ),
                "multi_candidate_frames": int(
                    (df["candidate_count"] > 1).sum()
                )
            })

            rows.append(metrics)

    results = pd.DataFrame(rows)

    columns = [
        "method", "detections", "coverage_pct",
        "rmse_px", "max_error_px",
        "precision_5_pct", "recall_5_pct",
        "precision_10_pct", "recall_10_pct"
    ]

    print("\n=== DETECTION ACCURACY ===")

    print(
        results[columns].round(3)
        .to_string(index=False)
    )

    print("\n=== RECOVERY AND REGRESSION ===")

    columns = [
        "method", "incorrect_10",
        "missing_visible", "new_detections",
        "new_correct_10", "new_incorrect_10",
        "lost_correct_10",
        "not_visible_predictions",
        "uncertain_predictions"
    ]

    print(results[columns].to_string(index=False))

    print("\n=== CACHED DETECTION AGREEMENT ===")

    columns = [
        "method", "shared_raw_frames",
        "identical_raw_positions"
    ]

    print(results[columns].to_string(index=False))

    if args.save:
        args.save.parent.mkdir(
            parents=True, exist_ok=True
        )

        results.to_csv(
            args.save, index=False, mode="x"
        )

        print("\nSaved:", args.save)

    print("\nDETECTION EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
