"""Evaluate reconstruction using improved real-world detections."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.outliers_v2 import remove_ball_outliers_v2
from src.hybrid_v2 import hybrid_reconstruction_v2


ROOT = Path("output/detection_experiments")
FUSION = ROOT / "fusion_round_001"
OUT = ROOT / "reconstruction_round_001"

COORDS = ["ball_x", "ball_y"]

VARIANTS = [
    "fusion_union",
    "fusion_temporal_both"
]


def positions(df):
    return df[COORDS].to_numpy(dtype=float)


def available(df):
    return np.isfinite(positions(df)).all(axis=1)


def validate(df, total):
    if len(df) != total:
        raise ValueError("Incorrect frame count")

    if df["frame"].tolist() != list(range(total)):
        raise ValueError("Frame alignment error")

    values = positions(df)

    valid = (
        np.isfinite(values).all(axis=1)
        | np.isnan(values).all(axis=1)
    )

    if not valid.all():
        raise ValueError("Invalid coordinates")


def infer():
    if OUT.exists():
        raise FileExistsError(OUT)

    with (FUSION / "manifest.json").open() as f:
        meta = json.load(f)

    total = meta["frames"]
    fps = meta["fps"]

    results = {}

    for variant in VARIANTS:

        fused = pd.read_csv(
            FUSION / f"{variant}.csv"
        ).sort_values("frame").reset_index(drop=True)

        validate(fused, total)

        raw = pd.DataFrame({
            "match_id": "sample_match_001",
            "frame": fused["frame"],
            "timestamp": fused["frame"] / fps,
            "ball_x": fused["ball_x"],
            "ball_y": fused["ball_y"],
            "detected": available(fused)
        })

        clean = remove_ball_outliers_v2(raw.copy())

        reconstructed = hybrid_reconstruction_v2(
            clean.copy(),
            max_gap=10,
            motion_gate=True
        )

        validate(clean, total)
        validate(reconstructed, total)

        observed = available(raw)
        retained = available(clean)
        final = available(reconstructed)

        if (retained & ~observed).any():
            raise ValueError(
                "Outlier detector unexpectedly filled gaps"
            )

        np.testing.assert_array_equal(
            positions(raw)[retained],
            positions(clean)[retained]
        )

        np.testing.assert_array_equal(
            positions(clean)[retained],
            positions(reconstructed)[retained]
        )

        rejected = observed & ~retained
        recovered = ~retained & final

        print(f"\n=== {variant.upper()} ===")
        print("Input observations:", observed.sum())
        print("Rejected observations:", rejected.sum())
        print("Retained observations:", retained.sum())
        print("Reconstructed positions:", recovered.sum())
        print("Final positions:", final.sum())
        print("Remaining missing:", (~final).sum())

        print(
            "Final coverage:",
            f"{100 * final.mean():.2f}%"
        )

        print("\nReconstruction decisions:")

        print(
            reconstructed.loc[
                ~retained, "reconstruction_reason"
            ].value_counts(dropna=False).to_string()
        )

        print("\nRemaining rejection reasons:")

        print(
            reconstructed.loc[
                ~final, "reconstruction_reason"
            ].value_counts(dropna=False).to_string()
        )

        if "noise_group" in reconstructed.columns:
            print("\nNoise groups:")

            print(
                reconstructed.loc[
                    ~retained, "noise_group"
                ].value_counts(dropna=False).to_string()
            )

        print("\nReconstructed frame indices:")
        print(np.flatnonzero(recovered).tolist())

        results[variant] = (raw, clean, reconstructed)

    OUT.mkdir(parents=True, exist_ok=False)

    for variant, stages in results.items():

        for stage, df in zip(
            ["input", "clean", "final"], stages
        ):
            df.to_csv(
                OUT / f"{variant}_{stage}.csv",
                index=False,
                mode="x"
            )

    manifest = {
        **meta,
        "reconstruction_variants": VARIANTS,
        "max_gap": 10,
        "motion_gate": True
    }

    with (OUT / "manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)

    print("\nRECONSTRUCTION INFERENCE COMPLETE")
    print("Ground truth was not accessed.")
    print("Saved:", OUT)


def benchmark():
    from scripts.benchmark_real import (
        validate_annotations,
        extract_positions
    )

    from scripts.evaluate_ball_detection import evaluate
    from src.extract import extract_tracking_data
    from src.transform import transform_ball_detections

    summary = OUT / "comparison.csv"

    if summary.exists():
        raise FileExistsError(summary)

    with (OUT / "manifest.json").open() as f:
        meta = json.load(f)

    total = meta["frames"]

    data = extract_tracking_data(
        "data/sample_tracking.json"
    )

    raw = extract_positions(
        transform_ball_detections(data),
        total,
        "cached_raw"
    )

    original = extract_positions(
        pd.read_csv("output/original/ball_tracking.csv"),
        total,
        "original_etl"
    )

    predictions = {
        "cached_raw": raw,
        "original_etl": original
    }

    for variant in VARIANTS:
        for stage in ["input", "clean", "final"]:

            name = f"{variant}_{stage}"

            df = pd.read_csv(OUT / f"{name}.csv")

            predictions[name] = extract_positions(
                df, total, name
            )

    print("All predictions loaded before ground truth.")

    annotations = validate_annotations(
        total, meta["width"], meta["height"]
    )

    if not annotations["video_sha256"].eq(
        meta["video_sha256"]
    ).all():
        raise ValueError("Video fingerprint mismatch")

    truth = annotations[COORDS].to_numpy(dtype=float)

    visible = annotations["status"].eq(
        "visible"
    ).to_numpy()

    uncertain = annotations["status"].eq(
        "uncertain"
    ).to_numpy()

    not_visible = annotations["status"].eq(
        "not_visible"
    ).to_numpy()

    rows = []

    for name, predicted in predictions.items():

        rows.append(evaluate(
            name, predicted, truth, visible,
            uncertain, raw, not_visible
        ))

    result = pd.DataFrame(rows)

    columns = [
        "method",
        "detections",
        "coverage_pct",
        "rmse_px",
        "max_error_px",
        "precision_5_pct",
        "recall_5_pct",
        "precision_10_pct",
        "recall_10_pct"
    ]

    print("\n=== COMPLETE TRACKING COMPARISON ===")

    print(
        result[columns].round(3)
        .to_string(index=False)
    )

    print("\n=== RECOVERY AND REGRESSION ===")

    print(result[[
        "method",
        "incorrect_10",
        "lost_correct_10",
        "missing_visible",
        "uncertain_predictions"
    ]].to_string(index=False))

    reconstruction_rows = []

    for variant in VARIANTS:

        initial = predictions[f"{variant}_input"]
        clean = predictions[f"{variant}_clean"]
        final = predictions[f"{variant}_final"]

        initial_available = np.isfinite(
            initial
        ).all(axis=1)

        clean_available = np.isfinite(
            clean
        ).all(axis=1)

        final_available = np.isfinite(
            final
        ).all(axis=1)

        initial_errors = np.linalg.norm(
            initial - truth, axis=1
        )

        errors = np.linalg.norm(
            final - truth, axis=1
        )

        rejected = initial_available & ~clean_available

        targets = visible & ~clean_available

        recovered = targets & final_available

        genuinely_new = (
            recovered & ~initial_available
        )

        correct = recovered & (errors <= 10)
        incorrect = recovered & (errors > 10)

        incorrect_rejections = (
            rejected
            & visible
            & (initial_errors <= 10)
        )

        selected = errors[recovered]

        metrics = {
            "variant": variant,
            "rejected": int(rejected.sum()),
            "incorrect_rejections": int(
                incorrect_rejections.sum()
            ),
            "visible_repair_targets": int(targets.sum()),
            "reconstructed_visible": int(recovered.sum()),
            "genuinely_new_visible": int(genuinely_new.sum()),
            "correct_10": int(correct.sum()),
            "incorrect_10": int(incorrect.sum()),
            "reconstruction_rmse_px": (
                float(np.sqrt(np.mean(selected ** 2)))
                if len(selected) else float("nan")
            ),
            "reconstruction_max_error_px": (
                float(selected.max())
                if len(selected) else float("nan")
            ),
            "reconstruction_precision_10_pct": (
                100 * correct.sum() / recovered.sum()
                if recovered.any() else float("nan")
            )
        }

        reconstruction_rows.append(metrics)

        print(f"\n=== RECONSTRUCTION ONLY: {variant} ===")

        for key, value in metrics.items():
            print(f"{key}: {value}")

        print(
            "Incorrect reconstructed frames:",
            np.flatnonzero(incorrect).tolist()
        )

        print("\nIndividual reconstructed positions:")

        for frame in np.flatnonzero(recovered):
            print(
                f"Frame {frame}: "
                f"error={errors[frame]:.3f}px"
            )

    result.to_csv(
        summary, index=False, mode="x"
    )

    pd.DataFrame(reconstruction_rows).to_csv(
        OUT / "reconstruction_only.csv",
        index=False,
        mode="x"
    )

    print("\nCOMBINED BENCHMARK COMPLETE")
    print("Saved:", OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode", choices=["infer", "evaluate"]
    )

    args = parser.parse_args()

    if args.mode == "infer":
        infer()
    else:
        benchmark()
