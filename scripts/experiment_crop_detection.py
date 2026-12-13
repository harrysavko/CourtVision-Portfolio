"""Motion-guided crop detection using existing YOLO weights."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd


ROOT = Path("output/detection_experiments")
FUSION = ROOT / "fusion_round_001"
OUT = ROOT / "crop_round_001"

VIDEO = Path("reference_ai/input_videos/input_video.mp4")
WEIGHTS = Path("reference_ai/models/yolo5_last.pt")

COORDS = ["ball_x", "ball_y"]

CROP_WIDTH = 960
CROP_HEIGHT = 544

SIZES = (320, 384)
CONFIDENCE = 0.05
GATE_PX = 18.0
AGREEMENT_PX = 6.0
AMBIGUITY_PX = 5.0
MAX_ANCHOR_DISTANCE = 6

VARIANTS = [
    "crop320",
    "crop384",
    "crop_consensus"
]


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def available(df):
    return np.isfinite(
        df[COORDS].to_numpy(dtype=float)
    ).all(axis=1)


def motion_estimate(frame, anchors, positions):
    """Estimate search position from frozen genuine observations."""

    index = np.searchsorted(anchors, frame)

    if index == 0 or index == len(anchors):
        return None

    left = anchors[index - 1]
    right = anchors[index]

    if (
        frame - left > MAX_ANCHOR_DISTANCE
        or right - frame > MAX_ANCHOR_DISTANCE
    ):
        return None

    alpha = (frame - left) / (right - left)

    expected = (
        positions[left]
        + alpha * (positions[right] - positions[left])
    )

    return expected


def crop_bounds(expected, width, height):
    """Create an in-bounds crop centered near predicted motion."""

    cw = min(CROP_WIDTH, width)
    ch = min(CROP_HEIGHT, height)

    x = int(round(expected[0] - cw / 2))
    y = int(round(expected[1] - ch / 2))

    x = max(0, min(x, width - cw))
    y = max(0, min(y, height - ch))

    return x, y, x + cw, y + ch


def select_candidate(candidates):
    """Reject distant or ambiguous model candidates."""

    ordered = sorted(
        candidates,
        key=lambda c: (
            c["motion_residual_px"],
            -c["confidence"]
        )
    )

    if not ordered:
        return None

    best = ordered[0]

    if best["motion_residual_px"] > GATE_PX:
        return None

    if len(ordered) > 1:

        margin = (
            ordered[1]["motion_residual_px"]
            - best["motion_residual_px"]
        )

        if margin < AMBIGUITY_PX:
            return None

    return best


def consensus(a, b):
    """Require agreement between two crop resolutions."""

    if a is None or b is None:
        return None

    distance = np.hypot(
        a["ball_x"] - b["ball_x"],
        a["ball_y"] - b["ball_y"]
    )

    if distance > AGREEMENT_PX:
        return None

    # Return an actual detection, never an averaged position.
    return min(
        (a, b),
        key=lambda c: c["motion_residual_px"]
    )


def insert_candidate(df, frame, candidate, source):

    if candidate is None:
        return

    if df.loc[frame, COORDS].notna().any():
        raise ValueError("Attempt to replace observation")

    for col in COORDS:
        df.loc[frame, col] = candidate[col]

    df.loc[frame, "confidence"] = candidate["confidence"]
    df.loc[frame, "source"] = source

    df.loc[frame, "temporal_residual_px"] = (
        candidate["motion_residual_px"]
    )


def infer():
    from ultralytics import YOLO
    import ultralytics
    import torch

    if OUT.exists():
        raise FileExistsError(OUT)

    with (FUSION / "manifest.json").open() as f:
        meta = json.load(f)

    if fingerprint(VIDEO) != meta["video_sha256"]:
        raise ValueError("Video fingerprint mismatch")

    if fingerprint(WEIGHTS) != meta["weights_sha256"]:
        raise ValueError("Weights fingerprint mismatch")

    base = pd.read_csv(
        FUSION / "fusion_temporal_both.csv"
    ).sort_values("frame").reset_index(drop=True)

    total = meta["frames"]

    if base["frame"].tolist() != list(range(total)):
        raise ValueError("Incorrect frame indices")

    positions = base[COORDS].to_numpy(dtype=float)

    if not (
        np.isfinite(positions).all(axis=1)
        | np.isnan(positions).all(axis=1)
    ).all():
        raise ValueError("Invalid input coordinates")

    original_mask = available(base)

    anchors = np.flatnonzero(original_mask)
    missing = np.flatnonzero(~original_mask)

    targets = {}

    for frame in missing:
        expected = motion_estimate(
            frame, anchors, positions
        )

        if expected is not None:
            targets[int(frame)] = expected

    print("Original observations:", len(anchors))
    print("Missing frames:", len(missing))
    print("Eligible crop targets:", len(targets))
    print("Ineligible targets:", len(missing) - len(targets))

    model = YOLO(str(WEIGHTS))

    if model.task != "detect":
        raise ValueError("Unexpected model task")

    if model.names.get(0) != "tennis ball":
        raise ValueError("Unexpected model class")

    variants = {
        name: base.copy()
        for name in VARIANTS
    }

    cap = cv2.VideoCapture(str(VIDEO))

    if not cap.isOpened():
        raise RuntimeError("Unable to open video")

    candidate_rows = []
    diagnostic_rows = []

    frame_id = 0
    start = perf_counter()

    try:
        while True:

            ok, frame = cap.read()

            if not ok:
                break

            current = frame_id
            frame_id += 1

            if current not in targets:
                continue

            expected = targets[current]

            height, width = frame.shape[:2]

            if (
                width != meta["width"]
                or height != meta["height"]
            ):
                raise ValueError("Unexpected frame dimensions")

            x1, y1, x2, y2 = crop_bounds(
                expected, width, height
            )

            crop = frame[y1:y2, x1:x2]

            chosen = {}

            for size in SIZES:

                result = model.predict(
                    crop,
                    conf=CONFIDENCE,
                    imgsz=size,
                    device="cpu",
                    classes=[0],
                    verbose=False
                )[0]

                candidates = []

                if result.boxes is not None:

                    boxes = result.boxes.xyxy.cpu().numpy()
                    scores = result.boxes.conf.cpu().numpy()

                    for box, score in zip(boxes, scores):

                        bx1, by1, bx2, by2 = map(float, box)

                        if not (
                            0 <= bx1 < bx2 <= crop.shape[1]
                            and 0 <= by1 < by2 <= crop.shape[0]
                            and np.isfinite(score)
                            and 0 <= score <= 1
                        ):
                            continue

                        # Convert crop coordinates to full image.
                        gx1 = bx1 + x1
                        gy1 = by1 + y1
                        gx2 = bx2 + x1
                        gy2 = by2 + y1

                        cx = (gx1 + gx2) / 2
                        cy = (gy1 + gy2) / 2

                        residual = float(np.hypot(
                            cx - expected[0],
                            cy - expected[1]
                        ))

                        candidate = {
                            "frame": current,
                            "imgsz": size,
                            "confidence": float(score),
                            "x1": gx1,
                            "y1": gy1,
                            "x2": gx2,
                            "y2": gy2,
                            "ball_x": cx,
                            "ball_y": cy,
                            "motion_residual_px": residual
                        }

                        candidates.append(candidate)
                        candidate_rows.append(candidate)

                chosen[size] = select_candidate(candidates)

            best320 = chosen[320]
            best384 = chosen[384]

            agreed = consensus(best320, best384)

            insert_candidate(
                variants["crop320"],
                current, best320, "crop320"
            )

            insert_candidate(
                variants["crop384"],
                current, best384, "crop384"
            )

            insert_candidate(
                variants["crop_consensus"],
                current, agreed, "crop_consensus"
            )

            diagnostic_rows.append({
                "frame": current,
                "expected_x": float(expected[0]),
                "expected_y": float(expected[1]),
                "crop_x1": x1,
                "crop_y1": y1,
                "crop_x2": x2,
                "crop_y2": y2,
                "accepted320": best320 is not None,
                "accepted384": best384 is not None,
                "accepted_consensus": agreed is not None
            })

            print(
                f"Frame {current}: "
                f"320={best320 is not None}, "
                f"384={best384 is not None}, "
                f"consensus={agreed is not None}",
                flush=True
            )

    finally:
        cap.release()

    if frame_id != total:
        raise ValueError("Video frame count mismatch")

    OUT.mkdir(parents=True, exist_ok=False)

    for name, df in variants.items():

        np.testing.assert_array_equal(
            df.loc[original_mask, COORDS].to_numpy(),
            base.loc[original_mask, COORDS].to_numpy()
        )

        count = int(available(df).sum())

        print(f"\n=== {name.upper()} ===")
        print("Additional detections:", count - len(anchors))
        print("Total detections:", count)
        print("Coverage:", f"{100 * count / total:.2f}%")

        df.to_csv(
            OUT / f"{name}.csv",
            index=False,
            mode="x"
        )

    pd.DataFrame(
        candidate_rows,
        columns=[
            "frame", "imgsz", "confidence",
            "x1", "y1", "x2", "y2",
            "ball_x", "ball_y",
            "motion_residual_px"
        ]
    ).to_csv(
        OUT / "all_crop_candidates.csv",
        index=False,
        mode="x"
    )

    pd.DataFrame(diagnostic_rows).to_csv(
        OUT / "crop_diagnostics.csv",
        index=False,
        mode="x"
    )

    manifest = {
        **meta,
        "crop_width": CROP_WIDTH,
        "crop_height": CROP_HEIGHT,
        "crop_imgsz": SIZES,
        "crop_confidence": CONFIDENCE,
        "crop_gate_px": GATE_PX,
        "crop_agreement_px": AGREEMENT_PX,
        "crop_ambiguity_px": AMBIGUITY_PX,
        "crop_max_anchor_distance": MAX_ANCHOR_DISTANCE,
        "crop_variants": VARIANTS,
        "crop_targets": len(targets),
        "device": "cpu",
        "crop_ultralytics_version": ultralytics.__version__,
        "crop_torch_version": torch.__version__,
        "crop_seconds": perf_counter() - start
    }

    with (OUT / "manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)

    print("\nCROP INFERENCE COMPLETE")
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

    raw_data = extract_tracking_data(
        "data/sample_tracking.json"
    )

    raw = extract_positions(
        transform_ball_detections(raw_data),
        total, "cached_raw"
    )

    paths = {
        "fusion": FUSION / "fusion_temporal_both.csv",
        "previous_combined": (
            ROOT / "reconstruction_round_001"
            / "fusion_temporal_both_final.csv"
        ),
        **{
            name: OUT / f"{name}.csv"
            for name in VARIANTS
        }
    }

    predictions = {
        name: extract_positions(
            pd.read_csv(path), total, name
        )
        for name, path in paths.items()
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

    base = predictions["fusion"]
    base_available = np.isfinite(base).all(axis=1)

    for name, points in {
        "cached_raw": raw,
        **predictions
    }.items():

        rows.append(evaluate(
            name, points, truth, visible,
            uncertain, raw, not_visible
        ))

        if name not in VARIANTS:
            continue

        detected = np.isfinite(points).all(axis=1)

        new = detected & ~base_available

        errors = np.linalg.norm(
            points - truth, axis=1
        )

        print(f"\n=== NEW CROP DETECTIONS: {name} ===")
        print("Added:", int(new.sum()))

        print(
            "Correct at 10 px:",
            int((new & visible & (errors <= 10)).sum())
        )

        print(
            "Incorrect at 10 px:",
            int((new & visible & (errors > 10)).sum())
        )

        print(
            "Uncertain predictions:",
            int((new & uncertain).sum())
        )

        for frame in np.flatnonzero(new):
            print(
                f"Frame {frame}: "
                f"error={errors[frame]:.3f}px"
            )

    results = pd.DataFrame(rows)

    columns = [
        "method", "detections", "coverage_pct",
        "rmse_px", "max_error_px",
        "precision_5_pct", "recall_5_pct",
        "precision_10_pct", "recall_10_pct"
    ]

    print("\n=== CROP DETECTION ACCURACY ===")
    print(
        results[columns].round(3)
        .to_string(index=False)
    )

    results.to_csv(
        summary, index=False, mode="x"
    )

    print("\nSaved:", summary)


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
