"""Multi-resolution detection fusion without ground-truth inference."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd


ROOT = Path("output/detection_experiments")

INPUTS = {
    "primary": "exp_640_c0025",
    "fallback": "exp_768_c015",
    "weak640": "exp_640_c001",
    "weak960": "exp_960_c015"
}

COORDS = ["ball_x", "ball_y"]

MAX_ANCHOR_DISTANCE = 4
GATE_PX = 18.0
AMBIGUITY_MARGIN_PX = 5.0


def available(df):
    return np.isfinite(
        df[COORDS].to_numpy(dtype=float)
    ).all(axis=1)


def load_experiment(name):
    directory = ROOT / INPUTS[name]

    with (directory / "metadata.json").open() as f:
        meta = json.load(f)

    df = pd.read_csv(
        directory / "frame_detections.csv"
    ).sort_values("frame").reset_index(drop=True)

    candidates = pd.read_csv(
        directory / "all_candidates.csv"
    )

    total = meta["frames_processed"]

    if df["frame"].tolist() != list(range(total)):
        raise ValueError(f"Invalid frames: {name}")

    positions = df[["top_x", "top_y"]].to_numpy(
        dtype=float
    )

    if not (
        np.isfinite(positions).all(axis=1)
        | np.isnan(positions).all(axis=1)
    ).all():
        raise ValueError(f"Invalid positions: {name}")

    if not candidates["frame"].isin(range(total)).all():
        raise ValueError(f"Invalid candidate frames: {name}")

    candidates = candidates.loc[
        candidates["class_id"] == meta["ball_class"]
    ].copy()

    values = candidates[
        ["x1", "y1", "x2", "y2", "confidence"]
    ].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite candidates: {name}")

    valid = (
        (candidates["x1"] >= 0)
        & (candidates["y1"] >= 0)
        & (candidates["x2"] <= meta["width"])
        & (candidates["y2"] <= meta["height"])
        & (candidates["x2"] > candidates["x1"])
        & (candidates["y2"] > candidates["y1"])
        & candidates["confidence"].between(0, 1)
    )

    if not valid.all():
        raise ValueError(f"Invalid bounding boxes: {name}")

    candidates["ball_x"] = (
        candidates["x1"] + candidates["x2"]
    ) / 2

    candidates["ball_y"] = (
        candidates["y1"] + candidates["y2"]
    ) / 2

    selected = df[
        ["frame", "top_x", "top_y", "top_confidence"]
    ].rename(columns={
        "top_x": "ball_x",
        "top_y": "ball_y",
        "top_confidence": "confidence"
    })

    selected["source"] = np.where(
        available(selected), name, "missing"
    )

    selected["temporal_residual_px"] = np.nan

    return meta, selected, candidates


def fill_missing(base, fallback):
    """Preserve all existing observations."""

    result = base.copy()

    if not result["frame"].equals(fallback["frame"]):
        raise ValueError("Frame mismatch")

    mask = ~available(result) & available(fallback)

    result.loc[mask, :] = fallback.loc[mask, :]

    return result


def temporal_fill(base, candidates, source):
    """Accept actual candidates near a frozen motion estimate."""

    result = base.copy()

    anchor_positions = base[COORDS].to_numpy(
        dtype=float
    )

    anchors = np.flatnonzero(available(base))

    grouped = {
        int(frame): group
        for frame, group in candidates.groupby("frame")
    }

    missing = np.flatnonzero(~available(base))

    for frame in missing:

        insertion = np.searchsorted(anchors, frame)

        # Require observations on both sides.
        if insertion == 0 or insertion == len(anchors):
            continue

        left = anchors[insertion - 1]
        right = anchors[insertion]

        if (
            frame - left > MAX_ANCHOR_DISTANCE
            or right - frame > MAX_ANCHOR_DISTANCE
        ):
            continue

        alpha = (frame - left) / (right - left)

        expected = (
            anchor_positions[left]
            + alpha * (
                anchor_positions[right]
                - anchor_positions[left]
            )
        )

        group = grouped.get(int(frame))

        if group is None or group.empty:
            continue

        positions = group[COORDS].to_numpy(
            dtype=float
        )

        residuals = np.linalg.norm(
            positions - expected, axis=1
        )

        order = np.argsort(residuals)

        best = order[0]

        if residuals[best] > GATE_PX:
            continue

        # Reject ambiguous competing candidates.
        if len(order) > 1:
            margin = (
                residuals[order[1]] - residuals[best]
            )

            if margin < AMBIGUITY_MARGIN_PX:
                continue

        candidate = group.iloc[best]

        result.loc[frame, COORDS] = (
            candidate[COORDS].to_numpy(dtype=float)
        )

        result.loc[frame, "confidence"] = (
            candidate["confidence"]
        )

        result.loc[frame, "source"] = source

        result.loc[frame, "temporal_residual_px"] = (
            residuals[best]
        )

    return result


def infer(out):
    """Generate and save predictions without annotations."""

    if out.exists():
        raise FileExistsError(out)

    start = perf_counter()

    loaded = {
        name: load_experiment(name)
        for name in INPUTS
    }

    meta = loaded["primary"][0]

    for name, (other, _, _) in loaded.items():
        for key in [
            "video_sha256", "weights_sha256",
            "frames_processed", "width", "height",
            "fps", "ball_class", "effective_device",
            "ultralytics_version", "torch_version"
        ]:
            if other[key] != meta[key]:
                raise ValueError(
                    f"Metadata mismatch: {name}: {key}"
                )

    primary = loaded["primary"][1]
    fallback = loaded["fallback"][1]

    overlap = available(primary) & available(fallback)

    print("=== DETECTOR OVERLAP ===")
    print("Primary:", available(primary).sum())
    print("Fallback:", available(fallback).sum())
    print("Shared frames:", overlap.sum())

    print(
        "Fallback-only observations:",
        (available(fallback) & ~available(primary)).sum()
    )

    if overlap.any():
        differences = np.linalg.norm(
            primary.loc[overlap, COORDS].to_numpy()
            - fallback.loc[overlap, COORDS].to_numpy(),
            axis=1
        )

        print(
            "Median shared-position difference:",
            round(float(np.median(differences)), 3)
        )

        print(
            "Maximum shared-position difference:",
            round(float(np.max(differences)), 3)
        )

    union = fill_missing(primary, fallback)

    # Both recovery passes use identical frozen anchors.
    recover640 = temporal_fill(
        union,
        loaded["weak640"][2],
        "temporal640"
    )

    recover960 = temporal_fill(
        union,
        loaded["weak960"][2],
        "temporal960"
    )

    combined = fill_missing(recover640, recover960)

    variants = {
        "primary640": primary,
        "fusion_union": union,
        "fusion_temporal640": recover640,
        "fusion_temporal960": recover960,
        "fusion_temporal_both": combined
    }

    original_mask = available(primary)

    out.mkdir(parents=True, exist_ok=False)

    for name, df in variants.items():

        assert np.array_equal(
            df.loc[original_mask, COORDS].to_numpy(),
            primary.loc[original_mask, COORDS].to_numpy()
        )

        df.to_csv(
            out / f"{name}.csv",
            index=False,
            mode="x"
        )

        print(f"\n=== {name.upper()} ===")
        print(df["source"].value_counts().to_string())
        print("Available:", available(df).sum())

    manifest = {
        "video_sha256": meta["video_sha256"],
        "weights_sha256": meta["weights_sha256"],
        "frames": meta["frames_processed"],
        "width": meta["width"],
        "height": meta["height"],
        "fps": meta["fps"],
        "inputs": INPUTS,
        "variants": list(variants),
        "max_anchor_distance": MAX_ANCHOR_DISTANCE,
        "gate_px": GATE_PX,
        "ambiguity_margin_px": AMBIGUITY_MARGIN_PX,
        "offline_bidirectional": True,
        "fusion_seconds": perf_counter() - start
    }

    with (out / "manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)

    print("\nFusion completed.")
    print("Ground truth was not accessed.")
    print("Saved:", out)


def benchmark(out):
    """Evaluate previously frozen predictions."""

    from scripts.benchmark_real import (
        validate_annotations,
        extract_positions
    )

    from scripts.evaluate_ball_detection import evaluate
    from src.extract import extract_tracking_data
    from src.transform import transform_ball_detections

    summary_path = out / "comparison.csv"

    if summary_path.exists():
        raise FileExistsError(summary_path)

    with (out / "manifest.json").open() as f:
        meta = json.load(f)

    total = meta["frames"]

    raw_data = extract_tracking_data(
        "data/sample_tracking.json"
    )

    raw = extract_positions(
        transform_ball_detections(raw_data),
        total, "cached_raw"
    )

    frames = {
        name: pd.read_csv(out / f"{name}.csv")
        for name in meta["variants"]
    }

    predictions = {
        name: extract_positions(df, total, name)
        for name, df in frames.items()
    }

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

    for name, positions in {
        "cached_raw": raw, **predictions
    }.items():

        rows.append(evaluate(
            name, positions, truth, visible,
            uncertain, raw, not_visible
        ))

        if name not in frames:
            continue

        errors = np.linalg.norm(
            positions - truth, axis=1
        )

        source = frames[name].sort_values(
            "frame"
        )["source"].to_numpy()

        print(f"\n=== SOURCE QUALITY: {name} ===")

        for label in np.unique(source):

            if label == "missing":
                continue

            mask = visible & (source == label)

            correct = mask & (errors <= 10)
            bad = mask & (errors > 10)

            print(
                label,
                "| visible:", int(mask.sum()),
                "| correct:", int(correct.sum()),
                "| incorrect:", int(bad.sum())
            )

            if bad.any():
                print(
                    "Incorrect frames:",
                    np.flatnonzero(bad).tolist()
                )

    result = pd.DataFrame(rows)

    columns = [
        "method", "detections", "coverage_pct",
        "rmse_px", "max_error_px",
        "precision_5_pct", "recall_5_pct",
        "precision_10_pct", "recall_10_pct"
    ]

    print("\n=== FUSION ACCURACY ===")

    print(
        result[columns].round(3)
        .to_string(index=False)
    )

    columns = [
        "method", "new_correct_10",
        "new_incorrect_10", "lost_correct_10",
        "incorrect_10", "missing_visible",
        "uncertain_predictions"
    ]

    print("\n=== RECOVERY AND REGRESSION ===")

    print(result[columns].to_string(index=False))

    result.to_csv(
        summary_path, index=False, mode="x"
    )

    print("\nSaved:", summary_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode", choices=["infer", "evaluate"]
    )

    parser.add_argument(
        "--out", required=True, type=Path
    )

    args = parser.parse_args()

    if args.mode == "infer":
        infer(args.out)
    else:
        benchmark(args.out)
