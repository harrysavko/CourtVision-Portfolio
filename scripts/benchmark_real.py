"""Evaluate frozen ball tracking methods against manual annotations."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.transform import transform_ball_detections
from src.outliers_v2 import remove_ball_outliers_v2
from src.hybrid_v2 import hybrid_reconstruction_v2


TRACKING = Path("data/sample_tracking.json")

VIDEO = Path(
    "reference_ai/input_videos/input_video.mp4"
)

ANNOTATIONS = Path(
    "output/real_validation/sample_match_001_annotations.csv"
)

ORIGINAL = Path(
    "output/original/ball_tracking.csv"
)

OUTPUT = Path(
    "output/real_validation/real_benchmark_frames.csv"
)

TOLERANCES = (3, 5, 10, 15)
COORDS = ["ball_x", "ball_y"]


def percentage(numerator, denominator):
    if denominator == 0:
        return float("nan")

    return 100 * numerator / denominator


def finite_positions(positions):
    return np.isfinite(positions).all(axis=1)


def extract_positions(df, total, name):
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"{name}: expected DataFrame, got {type(df)}"
        )

    required = {"frame", "ball_x", "ball_y"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"{name}: unexpected columns {list(df.columns)}"
        )

    if len(df) != total:
        raise ValueError(f"{name}: incorrect row count")

    if df["frame"].duplicated().any():
        raise ValueError(f"{name}: duplicate frames")

    if set(df["frame"]) != set(range(total)):
        raise ValueError(f"{name}: incorrect frame indices")

    return (
        df.sort_values("frame")[COORDS]
        .to_numpy(dtype=float)
    )


def distance(predicted, truth):
    return np.linalg.norm(predicted - truth, axis=1)


def error_summary(errors, mask):
    selected = errors[mask]

    if len(selected) == 0:
        return "No evaluable positions"

    return (
        f"RMSE={np.sqrt(np.mean(selected ** 2)):.3f} "
        f"MAE={np.mean(selected):.3f} "
        f"Median={np.median(selected):.3f} "
        f"P95={np.percentile(selected, 95):.3f} "
        f"Max={np.max(selected):.3f}"
    )


def evaluate(name, predicted, truth, visible, uncertain):
    available = finite_positions(predicted)
    comparable = available & visible
    errors = distance(predicted, truth)

    print(f"\n{name.upper()}")
    print("-" * 68)

    print(
        f"Available positions: {available.sum()}/{len(available)}"
    )

    print(
        f"Overall coverage: {available.mean():.2%}"
    )

    print(
        f"Visible-frame coverage: "
        f"{percentage(comparable.sum(), visible.sum()):.2f}%"
    )

    print(
        f"Predictions on uncertain frames: "
        f"{(available & uncertain).sum()}"
    )

    print("\nPositional errors (pixels):")
    print(error_summary(errors, comparable))

    print(
        "\nTolerance   Correct   Incorrect   Missing"
        "   Precision   Recall"
    )

    for tolerance in TOLERANCES:
        correct = comparable & (errors <= tolerance)
        incorrect = comparable & (errors > tolerance)
        missing = visible & ~available

        precision = percentage(
            correct.sum(), comparable.sum()
        )

        recall = percentage(
            correct.sum(), visible.sum()
        )

        print(
            f"{tolerance:>7}px"
            f"{correct.sum():>10}"
            f"{incorrect.sum():>12}"
            f"{missing.sum():>10}"
            f"{precision:>11.2f}%"
            f"{recall:>9.2f}%"
        )

    return errors


def validate_annotations(total, width, height):
    df = pd.read_csv(ANNOTATIONS).sort_values("frame")

    if len(df) != total:
        raise ValueError("Incomplete annotations")

    if set(df["frame"]) != set(range(total)):
        raise ValueError("Annotation frame mismatch")

    if df["frame"].duplicated().any():
        raise ValueError("Duplicate annotation frames")

    valid_statuses = {"visible", "not_visible", "uncertain"}

    if not df["status"].isin(valid_statuses).all():
        raise ValueError("Invalid annotation status")

    with VIDEO.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()

    if not df["video_sha256"].eq(digest).all():
        raise ValueError("Video fingerprint mismatch")

    truth = df[COORDS].to_numpy(dtype=float)
    visible = df["status"].eq("visible").to_numpy()

    if not finite_positions(truth)[visible].all():
        raise ValueError("Invalid visible coordinates")

    if not np.isnan(truth[~visible]).all():
        raise ValueError("Unexpected nonvisible coordinates")

    if not (
        (truth[visible, 0] >= 0).all()
        and (truth[visible, 0] < width).all()
        and (truth[visible, 1] >= 0).all()
        and (truth[visible, 1] < height).all()
    ):
        raise ValueError("Coordinates outside video")

    return df


def main():
    with TRACKING.open() as f:
        data = json.load(f)

    total = data["total_frames"]

    print("=== COURTVISION REAL VIDEO BENCHMARK ===")
    print(f"Match: {data['match_id']}")
    print(f"Frames: {total}")
    print(f"FPS: {data['fps']}")
    print(f"Resolution: {data['width']} x {data['height']}")

    # PHASE A: Generate predictions without accessing ground truth.
    raw_df = transform_ball_detections(data)

    raw = extract_positions(
        raw_df, total, "raw"
    )

    original_df = pd.read_csv(ORIGINAL)

    if "match_id" in original_df.columns:
        if not original_df["match_id"].eq(
            data["match_id"]
        ).all():
            raise ValueError("Original ETL match ID mismatch")

    if "timestamp" in original_df.columns:
        ordered = original_df.sort_values("frame")
        expected = np.arange(total) / data["fps"]

        if not np.allclose(
            ordered["timestamp"].to_numpy(dtype=float),
            expected,
            atol=0.001,
            rtol=0,
        ):
            raise ValueError("Original ETL timestamp mismatch")

    original = extract_positions(
        original_df, total, "original_etl"
    )

    clean_df = remove_ball_outliers_v2(raw_df.copy())

    cleaned = extract_positions(
        clean_df, total, "gap_aware_v2"
    )

    reconstructed_df = hybrid_reconstruction_v2(
        clean_df.copy()
    )

    reconstructed = extract_positions(
        reconstructed_df, total, "hybrid_v2"
    )

    predictions = {
        "raw": raw,
        "original_etl": original,
        "cleaned_v2": cleaned,
        "reconstructed_v2": reconstructed,
    }

    raw_available = finite_positions(raw)
    clean_available = finite_positions(cleaned)
    final_available = finite_positions(reconstructed)

    if (clean_available & ~raw_available).any():
        raise ValueError("Preprocessing unexpectedly filled gaps")

    if not np.allclose(
        raw[clean_available],
        cleaned[clean_available],
    ):
        raise ValueError("Preprocessing changed retained observations")

    if not np.allclose(
        cleaned[clean_available],
        reconstructed[clean_available],
    ):
        raise ValueError("Reconstruction changed retained observations")

    print("\nAll predictions generated before loading ground truth.")

    # PHASE B: Load manual annotations only for evaluation.
    annotations = validate_annotations(
        total, data["width"], data["height"]
    )

    truth = annotations[COORDS].to_numpy(dtype=float)

    visible = annotations["status"].eq("visible").to_numpy()

    uncertain = (
        annotations["status"].eq("uncertain").to_numpy()
    )

    print("\n=== GROUND TRUTH ===")
    print(annotations["status"].value_counts().to_string())

    print("\n=== STAGE COMPARISON ===")

    errors = {}

    for name, predicted in predictions.items():
        errors[name] = evaluate(
            name, predicted, truth, visible, uncertain
        )

    print("\n=== OUTLIER REJECTION ===")

    rejected = raw_available & ~clean_available
    evaluable_rejected = rejected & visible

    print(f"Total rejected: {rejected.sum()}")
    print(f"Evaluable rejected: {evaluable_rejected.sum()}")

    for tolerance in TOLERANCES:
        bad_raw = (
            raw_available
            & visible
            & (errors["raw"] > tolerance)
        )

        good_raw = (
            raw_available
            & visible
            & (errors["raw"] <= tolerance)
        )

        correct_rejections = (
            rejected & bad_raw
        ).sum()

        incorrect_rejections = (
            rejected & good_raw
        ).sum()

        print(f"\nTolerance: {tolerance}px")
        print(f"Incorrect raw positions: {bad_raw.sum()}")
        print(f"Correct rejections: {correct_rejections}")
        print(f"Incorrect rejections: {incorrect_rejections}")

        print(
            f"Rejection recall: "
            f"{percentage(correct_rejections, bad_raw.sum()):.2f}%"
        )

        print(
            f"Rejection precision: "
            f"{percentage(correct_rejections, evaluable_rejected.sum()):.2f}%"
        )

    print("\n=== RECONSTRUCTION-ONLY EVALUATION ===")

    targets = visible & ~clean_available
    filled = targets & final_available

    print(f"Visible repair targets: {targets.sum()}")
    print(f"Reconstructed visible frames: {filled.sum()}")

    print(
        f"Recovery: "
        f"{percentage(filled.sum(), targets.sum()):.2f}%"
    )

    final_errors = errors["reconstructed_v2"]

    print(error_summary(final_errors, filled))

    for tolerance in TOLERANCES:
        safe = filled & (final_errors <= tolerance)
        bad = filled & (final_errors > tolerance)

        print(
            f"{tolerance:>2}px | "
            f"Safe={safe.sum():>3} | "
            f"Bad={bad.sum():>3} | "
            f"Safe recovery="
            f"{percentage(safe.sum(), targets.sum()):.2f}% | "
            f"Bad acceptance="
            f"{percentage(bad.sum(), filled.sum()):.2f}%"
        )

    print("\n=== FIXED REPAIR TARGETS ===")

    for tolerance in TOLERANCES:
        fixed = visible & (
            ~raw_available
            | (errors["raw"] > tolerance)
        )

        print(f"\nTolerance: {tolerance}px")
        print(f"Fixed repair targets: {fixed.sum()}")

        for name, positions in predictions.items():
            repaired = fixed & finite_positions(positions)
            safe = repaired & (errors[name] <= tolerance)
            bad = repaired & (errors[name] > tolerance)

            print(
                f"{name:20s} "
                f"Filled={repaired.sum():>3} "
                f"Safe={safe.sum():>3} "
                f"Bad={bad.sum():>3} "
                f"Safe recovery="
                f"{percentage(safe.sum(), fixed.sum()):.2f}%"
            )

    # PHASE C: Export separate evaluation data for visualizations.
    result = pd.DataFrame({
        "frame": np.arange(total),
        "timestamp": np.arange(total) / data["fps"],
        "ground_truth_x": truth[:, 0],
        "ground_truth_y": truth[:, 1],
        "ground_truth_status": annotations["status"].to_numpy(),
        "video_sha256": annotations["video_sha256"].to_numpy(),
        "outlier_rejected": rejected,
        "reconstructed": ~clean_available & final_available,
    })

    for name, positions in predictions.items():
        result[f"{name}_x"] = positions[:, 0]
        result[f"{name}_y"] = positions[:, 1]
        result[f"{name}_error_px"] = errors[name]

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    # Exclusive creation prevents overwriting existing results.
    if OUTPUT.exists():
        print(f"\nExisting results preserved: {OUTPUT}")
    else:
        with OUTPUT.open("x") as f:
            result.to_csv(f, index=False)

        print(f"\nSaved evaluation results: {OUTPUT}")

    print("\nREAL VIDEO BENCHMARK COMPLETE")


if __name__ == "__main__":
    main()
