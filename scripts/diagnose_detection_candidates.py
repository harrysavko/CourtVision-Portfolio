"""Retrospective cached detection diagnostics.

Phase 12.8.2 and 12.8.3.

Ground truth is used only for evaluation.
This script is not part of the inference pipeline.
No model inference is performed.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("output/independent_validation")
OUT = ROOT / "diagnostic_v1_round_001"

RALLIES = [
    "independent_001",
    "independent_002",
]

PASSES = {
    "baseline": "baseline_640_c015",
    "primary": "exp_640_c0025",
    "fallback": "exp_768_c015",
    "weak640": "exp_640_c001",
    "weak960": "exp_960_c015",
}

V1_PASSES = [
    "primary",
    "fallback",
    "weak640",
    "weak960",
]

METHODS = [
    "original_ai",
    "original_etl",
    "primary",
    "fused",
    "gap_aware",
    "tracking_v1",
]

THRESHOLD = 10.0

CONFIG_HASH = (
    "e170666084d1d6823427b2a4918edd8a"
    "032e707cca08e73a1fe7c248371e3fa2"
)


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_predictions(folder):
    manifest = json.loads(
        (folder / "prediction_manifest.json").read_text()
    )

    if manifest["configuration_sha256"] != CONFIG_HASH:
        raise ValueError("Configuration mismatch")

    if manifest["ground_truth_accessed"] is not False:
        raise ValueError("Ground-truth isolation violation")

    for name, expected in (
        manifest["prediction_artifact_sha256"].items()
    ):
        if fingerprint(folder / name) != expected:
            raise ValueError(f"Prediction changed: {name}")

    return manifest


def load_candidates(directory, annotations):
    metadata = json.loads(
        (directory / "metadata.json").read_text()
    )

    df = pd.read_csv(directory / "all_candidates.csv")

    df = df.loc[
        df["class_id"] == metadata["ball_class"]
    ].copy()

    df["candidate_x"] = (df["x1"] + df["x2"]) / 2
    df["candidate_y"] = (df["y1"] + df["y2"]) / 2

    df["box_width"] = df["x2"] - df["x1"]
    df["box_height"] = df["y2"] - df["y1"]
    df["box_area"] = df["box_width"] * df["box_height"]

    if not df["frame"].isin(annotations["frame"]).all():
        raise ValueError("Candidate frame mismatch")

    truth = annotations.rename(columns={
        "ball_x": "truth_x",
        "ball_y": "truth_y",
    })

    df = df.merge(
        truth[["frame", "truth_x", "truth_y", "status"]],
        on="frame",
        how="left",
        validate="many_to_one",
    )

    df["error_px"] = np.hypot(
        df["candidate_x"] - df["truth_x"],
        df["candidate_y"] - df["truth_y"],
    ).where(df["status"].eq("visible"))

    df = df.sort_values(
        ["frame", "confidence", "returned_order"],
        ascending=[True, False, True],
    ).reset_index(drop=True)

    df["confidence_rank"] = (
        df.groupby("frame").cumcount() + 1
    )

    df["correct_5"] = (
        df["status"].eq("visible")
        & df["error_px"].le(5)
    )

    df["correct_10"] = (
        df["status"].eq("visible")
        & df["error_px"].le(THRESHOLD)
    )

    return df


def summarize_pool(pool, visible, rally, name):
    """One row per visible frame, including empty candidate pools."""

    rows = []

    grouped = {
        frame: group
        for frame, group in pool.groupby("frame")
    }

    for frame in visible["frame"]:
        group = grouped.get(frame)

        if group is None:
            rows.append({
                "rally": rally,
                "detector": name,
                "frame": frame,
                "candidate_count": 0,
                "correct_candidates_5": 0,
                "correct_candidates_10": 0,
                "best_candidate_error_px": np.nan,
                "best_correct_rank_10": np.nan,
                "highest_confidence": np.nan,
                "highest_confidence_error_px": np.nan,
                "top_correct_10": False,
            })
            continue

        top = group.iloc[0]

        correct = group.loc[group["correct_10"]]

        rows.append({
            "rally": rally,
            "detector": name,
            "frame": frame,
            "candidate_count": len(group),
            "correct_candidates_5": int(
                group["correct_5"].sum()
            ),
            "correct_candidates_10": len(correct),
            "best_candidate_error_px": group[
                "error_px"
            ].min(),
            "best_correct_rank_10": (
                correct["confidence_rank"].min()
                if not correct.empty else np.nan
            ),
            "highest_confidence": top["confidence"],
            "highest_confidence_error_px": top["error_px"],
            "top_correct_10": bool(top["correct_10"]),
        })

    return pd.DataFrame(rows)


def aggregate_pool(df, rally, name):
    available = df["candidate_count"].gt(0)
    oracle5 = df["correct_candidates_5"].gt(0)
    oracle10 = df["correct_candidates_10"].gt(0)
    top10 = df["top_correct_10"]

    n = len(df)

    return {
        "rally": rally,
        "detector": name,
        "visible_frames": n,
        "frames_with_candidates": int(available.sum()),
        "oracle_correct_5": int(oracle5.sum()),
        "oracle_correct_10": int(oracle10.sum()),
        "oracle_recall_5_pct": 100 * oracle5.sum() / n,
        "oracle_recall_10_pct": 100 * oracle10.sum() / n,
        "top_correct_10": int(top10.sum()),
        "top_recall_10_pct": 100 * top10.sum() / n,
        "top_precision_10_pct": (
            100 * top10.sum() / available.sum()
            if available.any() else np.nan
        ),
        "correct_candidate_ranked_lower": int(
            (oracle10 & ~top10).sum()
        ),
        "no_correct_candidate": int((~oracle10).sum()),
        "no_candidates": int((~available).sum()),
    }


def union_pool(pools, names):
    """Retain all cached candidates, including duplicates."""

    result = pd.concat(
        [pools[name] for name in names],
        ignore_index=True,
    )

    result = result.sort_values(
        ["frame", "confidence", "detector", "returned_order"],
        ascending=[True, False, True, True],
    ).reset_index(drop=True)

    result["confidence_rank"] = (
        result.groupby("frame").cumcount() + 1
    )

    return result


def classify_prediction(row):
    available = (
        np.isfinite(row["prediction_x"])
        and np.isfinite(row["prediction_y"])
    )

    if row["status"] != "visible":
        return (
            row["status"]
            + ("_predicted" if available else "_missing")
        )

    oracle = row["correct_candidates_10"] > 0

    if available and row["error_px"] <= THRESHOLD:
        return "correct"

    if available:
        if oracle:
            return "incorrect_correct_candidate_available"

        return "incorrect_no_correct_candidate"

    if oracle:
        return "missing_correct_candidate_available"

    return "missing_no_correct_candidate"


def main():
    if OUT.exists():
        raise FileExistsError(
            f"Diagnostic output already exists: {OUT}"
        )

    config = Path("configs/tracking_v1_frozen.json")

    if fingerprint(config) != CONFIG_HASH:
        raise ValueError("Frozen configuration changed")

    registry = json.loads(
        (ROOT / "footage_manifest.json").read_text()
    )

    errors = pd.read_csv(
        ROOT / "evaluation_v1" / "frame_errors.csv"
    )

    all_candidates = []
    all_pool_frames = []
    all_failures = []
    input_hashes = {}

    for rally in RALLIES:
        print(f"\nProcessing {rally}")

        folder = ROOT / rally
        predictions = folder / "predictions_v1"

        verify_predictions(predictions)

        annotation_path = folder / "annotations.csv"

        annotations = pd.read_csv(annotation_path)

        spec = registry["rallies"][rally]

        assert annotations["frame"].tolist() == list(
            range(spec["validation_frames"])
        )

        assert annotations["video_sha256"].eq(
            spec["sha256"]
        ).all()

        assert annotations["status"].isin([
            "visible", "uncertain", "not_visible"
        ]).all()

        visible = annotations.loc[
            annotations["status"].eq("visible")
        ].copy()

        assert np.isfinite(
            visible[["ball_x", "ball_y"]].to_numpy()
        ).all()

        input_hashes[str(annotation_path)] = fingerprint(
            annotation_path
        )

        pools = {}

        for name, directory in PASSES.items():
            path = predictions / "detections" / directory

            pool = load_candidates(path, annotations)

            pool["rally"] = rally
            pool["detector"] = name

            pools[name] = pool
            all_candidates.append(pool)

            all_pool_frames.append(
                summarize_pool(pool, visible, rally, name)
            )

        # Primary diagnostic: candidates from V1's four passes.
        v1_pool = union_pool(pools, V1_PASSES)

        v1_frames = summarize_pool(
            v1_pool, visible, rally, "v1_union"
        )

        all_pool_frames.append(v1_frames)

        # Secondary diagnostic: include the original baseline pass.
        full_pool = union_pool(pools, list(PASSES))

        all_pool_frames.append(
            summarize_pool(
                full_pool, visible, rally, "all_five_passes"
            )
        )

        rally_errors = errors.loc[
            errors["rally"].eq(rally)
            & errors["method"].isin(METHODS)
        ].copy()

        assert len(rally_errors) == (
            len(annotations) * len(METHODS)
        )

        for method in METHODS:
            method_errors = rally_errors.loc[
                rally_errors["method"].eq(method)
            ].sort_values("frame")

            assert method_errors["frame"].tolist() == (
                annotations["frame"].tolist()
            )

            assert method_errors["status"].tolist() == (
                annotations["status"].tolist()
            )

            np.testing.assert_allclose(
                method_errors[["truth_x", "truth_y"]],
                annotations[["ball_x", "ball_y"]],
                equal_nan=True,
                rtol=0,
                atol=1e-8,
            )

        failures = rally_errors.merge(
            v1_frames[[
                "frame",
                "candidate_count",
                "correct_candidates_10",
                "best_candidate_error_px",
                "best_correct_rank_10",
            ]],
            on="frame",
            how="left",
            validate="many_to_one",
        )

        failures["correct_candidates_10"] = failures[
            "correct_candidates_10"
        ].fillna(0).astype(int)

        failures["diagnosis"] = failures.apply(
            classify_prediction, axis=1
        )

        source = pd.read_csv(
            predictions / "fusion_temporal_both.csv"
        )

        source = source[[
            "frame", "source", "confidence",
            "temporal_residual_px",
        ]].rename(columns={
            "source": "fused_source",
            "confidence": "fused_confidence",
        })

        failures = failures.merge(
            source,
            on="frame",
            how="left",
            validate="many_to_one",
        )

        all_failures.append(failures)

        print("Visible frames:", len(visible))
        print("Cached candidates:", sum(
            len(pool) for pool in pools.values()
        ))
        print("Prediction fingerprints: VERIFIED")

    candidate_df = pd.concat(
        all_candidates, ignore_index=True
    )

    pool_df = pd.concat(
        all_pool_frames, ignore_index=True
    )

    failure_df = pd.concat(
        all_failures, ignore_index=True
    )

    summary_rows = []

    for (rally, detector), df in pool_df.groupby(
        ["rally", "detector"]
    ):
        summary_rows.append(
            aggregate_pool(df, rally, detector)
        )

    for detector, df in pool_df.groupby("detector"):
        summary_rows.append(
            aggregate_pool(df, "combined", detector)
        )

    summary = pd.DataFrame(summary_rows)

    failure_summary = (
        failure_df
        .groupby(["rally", "method", "diagnosis"])
        .size()
        .rename("frames")
        .reset_index()
    )

    combined_failures = (
        failure_df
        .groupby(["method", "diagnosis"])
        .size()
        .rename("frames")
        .reset_index()
    )

    combined_failures.insert(0, "rally", "combined")

    failure_summary = pd.concat(
        [failure_summary, combined_failures],
        ignore_index=True,
    )

    rank_summary = (
        pool_df.loc[
            pool_df["correct_candidates_10"].gt(0)
        ]
        .groupby([
            "rally", "detector", "best_correct_rank_10"
        ])
        .size()
        .rename("frames")
        .reset_index()
    )

    # Only create the destination after input analysis succeeds.
    OUT.mkdir(parents=True, exist_ok=False)

    tables = {
        "candidate_errors.csv": candidate_df,
        "frame_candidate_availability.csv": pool_df,
        "detector_summary.csv": summary,
        "prediction_failure_details.csv": failure_df,
        "prediction_failure_summary.csv": failure_summary,
        "confidence_rank_summary.csv": rank_summary,
    }

    for name, df in tables.items():
        df.to_csv(OUT / name, index=False, mode="x")

    input_hashes[str(config)] = fingerprint(config)

    error_path = ROOT / "evaluation_v1" / "frame_errors.csv"
    input_hashes[str(error_path)] = fingerprint(error_path)

    report = {
        "phase": "12.8.2-12.8.3",
        "purpose": "retrospective_detection_diagnostics",
        "configuration_sha256": CONFIG_HASH,
        "threshold_px": THRESHOLD,
        "rallies": RALLIES,
        "ground_truth_used_for_evaluation_only": True,
        "inference_performed": False,
        "production_algorithm_changed": False,
        "rallies_now_development_diagnostic_data": True,
        "candidate_oracle_is_not_deployable": True,
        "duplicate_candidates_retained": True,
        "cross_resolution_confidence_calibrated": False,
        "input_sha256": input_hashes,
        "output_sha256": {
            name: fingerprint(OUT / name)
            for name in tables
        },
    }

    with (OUT / "diagnostic_manifest.json").open("x") as f:
        json.dump(report, f, indent=2)

    columns = [
        "rally",
        "detector",
        "visible_frames",
        "frames_with_candidates",
        "oracle_correct_10",
        "oracle_recall_10_pct",
        "top_correct_10",
        "top_precision_10_pct",
        "correct_candidate_ranked_lower",
        "no_correct_candidate",
    ]

    print("\n===== DETECTOR AND ORACLE SUMMARY =====")
    print(summary[columns].round(3).to_string(index=False))

    print("\n===== TRACKING V1 FAILURE BREAKDOWN =====")
    print(
        failure_summary.loc[
            failure_summary["method"].eq("tracking_v1")
        ].to_string(index=False)
    )

    print("\n===== PRIMARY FAILURE BREAKDOWN =====")
    print(
        failure_summary.loc[
            failure_summary["method"].eq("primary")
        ].to_string(index=False)
    )

    print("\n===== CORRECT CANDIDATE CONFIDENCE RANKS =====")
    print(rank_summary.to_string(index=False))

    print("\nTotal cached candidates:", len(candidate_df))
    print("Saved diagnostics:", OUT)
    print("No YOLO inference performed.")
    print("No original results modified.")
    print("Ground truth used only for retrospective evaluation.")


if __name__ == "__main__":
    main()
