"""CourtVision Tracking V1: frozen offline inference, no annotation input.

Detector and fusion logic derived from the fingerprinted development scripts.
Run from the repository root with python -m scripts.run_tracking_v1.
"""
import argparse
import hashlib
import io
import json
import time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

CONFIG = Path("configs/tracking_v1_frozen.json")
CONFIG_HASH = "e170666084d1d6823427b2a4918edd8a032e707cca08e73a1fe7c248371e3fa2"
DEV = Path("output/detection_experiments")
REGISTRY = Path("output/independent_validation/footage_manifest.json")
PASSES = {
    "primary": (640, 0.025),
    "fallback": (768, 0.15),
    "weak640": (640, 0.01),
    "weak960": (960, 0.15),
}

def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def center(box):
    if box is None:
        return None, None

    return (
        (box["x1"] + box["x2"]) / 2,
        (box["y1"] + box["y2"]) / 2
    )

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


def load_experiment(root, name):
    directory = root / INPUTS[name]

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


def detect(video, weights, out, conf, imgsz, start_frame, limit):
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO
    args = SimpleNamespace(conf=conf, imgsz=imgsz, limit=limit, device="cpu",
                           ball_class=0, out=out)
    if start_frame < 0 or limit <= 0:
        raise ValueError("Invalid frame window")
    if not 0 < args.conf <= 1:
        raise ValueError("Invalid confidence threshold")

    if args.limit is not None and args.limit <= 0:
        raise ValueError("Invalid frame limit")

    if not video.is_file():
        raise FileNotFoundError(video)

    if not weights.is_file():
        raise FileNotFoundError(weights)

    if args.out.exists():
        raise FileExistsError(args.out)

    print("=== COURTVISION DETECTION EXPERIMENT ===")
    print("Ultralytics:", ultralytics.__version__)
    print("Torch:", torch.__version__)
    print("MPS available:", torch.backends.mps.is_available())
    print("Weights:", weights)

    model = YOLO(str(weights))

    if model.task != "detect":
        raise ValueError(f"Unexpected model task: {model.task}")

    names = {int(k): str(v) for k, v in model.names.items()}

    print("Model task:", model.task)
    print("Model classes:", names)
    print("Checkpoint overrides:", model.overrides)

    if args.ball_class is not None:
        ball_class = args.ball_class

    elif len(names) == 1:
        ball_class = next(iter(names))

    else:
        matches = [
            k for k, v in names.items()
            if v.lower().replace("_", " ").replace("-", " ").strip()
            in {"ball", "tennis ball", "sports ball"}
        ]

        if len(matches) != 1:
            raise ValueError(
                "Cannot identify ball class automatically. "
                "Specify --ball-class."
            )

        ball_class = matches[0]

    if ball_class not in names:
        raise ValueError("Invalid ball class")

    print("Selected ball class:", ball_class, names[ball_class])

    options = {
        "conf": args.conf,
        "verbose": False
    }

    if args.imgsz is not None:
        options["imgsz"] = args.imgsz

    if args.device is not None:
        options["device"] = args.device

    cap = cv2.VideoCapture(str(video))

    if not cap.isOpened():
        raise RuntimeError("Unable to open video")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if not fps > 0 or width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Invalid video metadata")

    print(f"Video: {width}x{height}, {fps} FPS")
    print("Prediction options:", options)

    args.out.mkdir(parents=True, exist_ok=False)

    candidates = []
    frames = []
    frame_id = 0

    experiment_start = time.perf_counter()

    try:
        # Sequential decode preserves exact original-frame alignment.
        for _ in range(start_frame):
            ok, _frame = cap.read()
            if not ok:
                raise RuntimeError("Could not reach registered start frame")
        while frame_id < args.limit:
            ok, frame = cap.read()

            if not ok:
                break

            start = time.perf_counter()

            result = model.predict(frame, **options)[0]

            elapsed_ms = 1000 * (time.perf_counter() - start)

            boxes = []

            if result.boxes is not None:
                xyxy = result.boxes.xyxy.cpu().numpy()
                conf = result.boxes.conf.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy()

                for rank, (bbox, score, cls) in enumerate(
                    zip(xyxy, conf, classes)
                ):
                    x1, y1, x2, y2 = map(float, bbox)

                    box = {
                        "frame": frame_id,
                        "returned_order": rank,
                        "class_id": int(cls),
                        "confidence": float(score),
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2
                    }

                    boxes.append(box)
                    candidates.append(box)

            # Reproduce the original tracker's selection.
            legacy = boxes[-1] if boxes else None

            # Experimental confidence-based selection.
            ball_boxes = [
                b for b in boxes
                if b["class_id"] == ball_class
            ]

            top = max(
                ball_boxes,
                key=lambda b: b["confidence"],
                default=None
            )

            legacy_x, legacy_y = center(legacy)
            top_x, top_y = center(top)

            frames.append({
                "frame": frame_id,
                "timestamp": frame_id / fps,
                "candidate_count": len(boxes),
                "ball_candidate_count": len(ball_boxes),
                "legacy_x": legacy_x,
                "legacy_y": legacy_y,
                "legacy_confidence": (
                    legacy["confidence"] if legacy else None
                ),
                "top_x": top_x,
                "top_y": top_y,
                "top_confidence": (
                    top["confidence"] if top else None
                ),
                "inference_ms": elapsed_ms
            })

            frame_id += 1

            if frame_id == 1:
                print("Effective image size:",
                      model.predictor.imgsz)
                print("Effective device:",
                      model.predictor.device)

            if frame_id % 25 == 0:
                print(f"Processed {frame_id} frames", flush=True)

    finally:
        cap.release()

    wall_seconds = time.perf_counter() - experiment_start

    if frame_id != args.limit:
        raise RuntimeError(f"Expected {args.limit} frames, decoded {frame_id}")

    frame_df = pd.DataFrame(frames)

    candidate_df = pd.DataFrame(
        candidates,
        columns=[
            "frame", "returned_order", "class_id",
            "confidence", "x1", "y1", "x2", "y2"
        ]
    )

    frame_df.to_csv(
        args.out / "frame_detections.csv",
        index=False,
        mode="x"
    )

    candidate_df.to_csv(
        args.out / "all_candidates.csv",
        index=False,
        mode="x"
    )

    metadata = {
        "video": str(video),
        "video_sha256": fingerprint(video),
        "weights": str(weights),
        "weights_sha256": fingerprint(weights),
        "ultralytics_version": ultralytics.__version__,
        "torch_version": torch.__version__,
        "confidence": args.conf,
        "requested_imgsz": args.imgsz,
        "effective_imgsz": model.predictor.imgsz,
        "effective_device": str(model.predictor.device),
        "ball_class": ball_class,
        "class_names": names,
        "frames_processed": frame_id,
        "frame_limit": args.limit,
        "start_frame": start_frame,
        "end_frame": start_frame + frame_id - 1,
        "width": width,
        "height": height,
        "fps": fps,
        "wall_seconds": wall_seconds
    }

    with (args.out / "metadata.json").open("x") as f:
        json.dump(metadata, f, indent=2)

    print("\n=== DETECTION SUMMARY ===")
    print("Frames processed:", frame_id)
    print("Total candidate boxes:", len(candidate_df))
    print("Legacy detections:", frame_df["legacy_x"].notna().sum())
    print("Top-confidence detections:", frame_df["top_x"].notna().sum())
    print("Frames with multiple candidates:",
          (frame_df["candidate_count"] > 1).sum())
    print("Total processing seconds:", round(wall_seconds, 3))
    print("Mean prediction ms:",
          round(frame_df["inference_ms"].mean(), 3))
    print("Median prediction ms:",
          round(frame_df["inference_ms"].median(), 3))
    print("Saved results:", args.out)
    print("Ground truth was not accessed.")


def read_json(path):
    with path.open() as f:
        return json.load(f)


def write_json(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def verify_frozen():
    if fingerprint(CONFIG) != CONFIG_HASH:
        raise ValueError("Frozen configuration fingerprint mismatch")
    cfg = read_json(CONFIG)
    for name, expected in cfg["provenance"]["pre_refactor_source_sha256"].items():
        if fingerprint(Path(name)) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    weights = Path(cfg["inference"]["model"])
    expected = cfg["provenance"]["development_artifact_sha256"][str(weights)]
    if fingerprint(weights) != expected:
        raise ValueError("Model weights changed")
    for package, expected in cfg["provenance"]["packages"].items():
        if expected is not None and version(package) != expected:
            raise ValueError(f"Frozen package version mismatch: {package}")
    return cfg, weights


def fuse(root, start_frame=0):
    loaded = {name: load_experiment(root, name) for name in INPUTS}
    meta = loaded["primary"][0]
    for name, (other, _, _) in loaded.items():
        for key in ("video_sha256", "weights_sha256", "frames_processed",
                    "width", "height", "fps", "ball_class", "effective_device",
                    "ultralytics_version", "torch_version"):
            if other[key] != meta[key]:
                raise ValueError(f"Detection metadata mismatch: {name}: {key}")
        if other.get("start_frame", 0) != start_frame:
            raise ValueError(f"Start frame mismatch: {name}")
        imgsz, conf = PASSES[name]
        if other["requested_imgsz"] != imgsz or other["confidence"] != conf:
            raise ValueError(f"Detection parameters mismatch: {name}")
    primary, fallback = loaded["primary"][1], loaded["fallback"][1]
    union = fill_missing(primary, fallback)
    recover640 = temporal_fill(union, loaded["weak640"][2], "temporal640")
    recover960 = temporal_fill(union, loaded["weak960"][2], "temporal960")
    combined = fill_missing(recover640, recover960)
    variants = {"primary640": primary, "fusion_union": union,
                "fusion_temporal640": recover640, "fusion_temporal960": recover960,
                "fusion_temporal_both": combined}
    for df in variants.values():
        np.testing.assert_array_equal(df.loc[available(primary), COORDS].to_numpy(),
                                      primary.loc[available(primary), COORDS].to_numpy())
    np.testing.assert_array_equal(combined.loc[available(union), COORDS].to_numpy(),
                                  union.loc[available(union), COORDS].to_numpy())
    return meta, variants


def validate(df, total):
    if df["frame"].tolist() != list(range(total)):
        raise ValueError("Frame alignment error")
    xy = df[COORDS].to_numpy(dtype=float)
    if not (np.isfinite(xy).all(axis=1) | np.isnan(xy).all(axis=1)).all():
        raise ValueError("Invalid coordinates")


def reconstruct(fused, fps, match_id):
    from src.outliers_v2 import remove_ball_outliers_v2
    from src.hybrid_v2 import hybrid_reconstruction_v2
    total = len(fused)
    validate(fused, total)
    raw = pd.DataFrame({"match_id": match_id, "frame": fused["frame"],
                        "timestamp": fused["frame"] / fps,
                        "ball_x": fused["ball_x"], "ball_y": fused["ball_y"],
                        "detected": available(fused)})
    clean = remove_ball_outliers_v2(raw.copy())
    final = hybrid_reconstruction_v2(clean.copy(), max_gap=10, motion_gate=True)
    validate(clean, total)
    validate(final, total)
    retained = available(clean)
    if (retained & ~available(raw)).any():
        raise ValueError("Outlier detector unexpectedly filled gaps")
    for df in (clean, final):
        np.testing.assert_array_equal(df.loc[retained, COORDS].to_numpy(),
                                      raw.loc[retained, COORDS].to_numpy())
    return raw, clean, final


def compare(actual, expected):
    if list(actual.columns) != list(expected.columns):
        raise ValueError("Parity column mismatch")
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False,
                                  check_exact=False, rtol=0, atol=1e-8)


def parity(cfg):
    # Read only: no detector/model inference or annotations.
    for name, expected in cfg["provenance"]["development_artifact_sha256"].items():
        if fingerprint(Path(name)) != expected:
            raise ValueError(f"Development artifact changed: {name}")
    meta, variants = fuse(DEV)
    for name, df in variants.items():
        expected = pd.read_csv(DEV / "fusion_round_001" / f"{name}.csv")
        compare(df, expected)
    # Original reconstruction consumed the fused CSV, not an in-memory table.
    fused = pd.read_csv(io.StringIO(variants["fusion_temporal_both"].to_csv(index=False)))
    stages = reconstruct(fused, meta["fps"], "sample_match_001")
    for name, df in zip(("input", "clean", "final"), stages):
        expected = pd.read_csv(DEV / "reconstruction_round_001" /
                               f"fusion_temporal_both_{name}.csv")
        compare(df, expected)
    print("PARITY PASSED: all five fusion variants and three reconstruction stages")
    print("Fused positions:", int(available(fused).sum()))
    print("Final positions:", int(available(stages[-1]).sum()))
    if int(available(fused).sum()) != 180 or int(available(stages[-1]).sum()) != 183:
        raise ValueError("Unexpected development counts")
    print("No saved results changed; no YOLO inference; no annotations read.")


def run(cfg, weights, registry, rally, out):
    registration = read_json(registry)
    if (registration["configuration_sha256"] != CONFIG_HASH or
            not registration["selection_before_inference"]):
        raise ValueError("Unregistered or mismatched validation selection")
    spec = registration["rallies"][rally]
    video = Path(spec["video"])
    if fingerprint(video) != spec["sha256"]:
        raise ValueError("Registered video fingerprint mismatch")
    first, last = spec["start_frame"], spec["end_frame"]
    if not 0 <= first <= last < spec["frames"]:
        raise ValueError("Invalid registered frame range")
    total = last - first + 1
    if total != spec["validation_frames"]:
        raise ValueError("Registered frame count mismatch")
    out.mkdir(parents=True, exist_ok=False)
    clock = time.perf_counter()
    detections = out / "detections"
    detect_start = time.perf_counter()
    for name, (imgsz, conf) in {**PASSES, "baseline": (640, 0.15)}.items():
        directory = INPUTS[name] if name in INPUTS else "baseline_640_c015"
        print(f"\n=== {name}: {imgsz} / {conf} ===", flush=True)
        detect(video, weights, detections / directory, conf, imgsz, first, total)
    detection_seconds = time.perf_counter() - detect_start
    fusion_start = time.perf_counter()
    meta, variants = fuse(detections, first)
    for key in ("width", "height", "fps"):
        if abs(meta[key] - spec[key]) > 0.01:
            raise ValueError(f"Video metadata mismatch: {key}")
    if meta["video_sha256"] != spec["sha256"] or meta["frames_processed"] != total:
        raise ValueError("Detection video or frame count mismatch")
    for name, df in variants.items():
        df.to_csv(out / f"{name}.csv", index=False, mode="x")
    fusion_seconds = time.perf_counter() - fusion_start
    recon_start = time.perf_counter()
    fused = pd.read_csv(out / "fusion_temporal_both.csv")
    raw, clean, final = reconstruct(fused, meta["fps"], rally)
    for name, df in zip(("input", "clean", "final"), (raw, clean, final)):
        df.to_csv(out / f"tracking_{name}.csv", index=False, mode="x")
    reconstruction_seconds = time.perf_counter() - recon_start
    baseline_dir = detections / "baseline_640_c015"
    baseline_meta = read_json(baseline_dir / "metadata.json")
    for key in ("video_sha256", "weights_sha256", "frames_processed", "width",
                "height", "fps", "start_frame", "ball_class", "effective_device"):
        if baseline_meta[key] != meta[key]:
            raise ValueError(f"Baseline metadata mismatch: {key}")
    baseline = pd.read_csv(baseline_dir / "frame_detections.csv")
    baseline = baseline[["frame", "legacy_x", "legacy_y"]].rename(
        columns={"legacy_x": "ball_x", "legacy_y": "ball_y"})
    validate(baseline, total)
    baseline.to_csv(out / "baseline_raw.csv", index=False, mode="x")
    # Map window-local indices to original frame IDs without re-encoding video.
    pd.DataFrame({"frame": range(total), "original_frame": range(first, last + 1)}).to_csv(
        out / "frame_map.csv", index=False, mode="x")
    source_hashes = {str(p): fingerprint(p) for p in sorted(Path("src").rglob("*.py"))}
    source_hashes[str(Path(__file__).resolve().relative_to(Path.cwd()))] = fingerprint(Path(__file__))
    files = {str(p.relative_to(out)): fingerprint(p) for p in sorted(out.rglob("*")) if p.is_file()}
    report = {"algorithm": cfg["algorithm_id"], "configuration_sha256": CONFIG_HASH,
              "registry_sha256": fingerprint(registry), "rally": rally, "video": spec,
              "weights_sha256": fingerprint(weights), "source_sha256": source_hashes,
              "prediction_artifact_sha256": files,
              "frame_indexing": "window_local_zero_based; see frame_map.csv",
              "timestamps": "nominal frame/fps; not exact presentation timestamps",
              "ground_truth_accessed": False, "device": "cpu",
              "detection_seconds_including_baseline": detection_seconds,
              "per_pass_seconds": {name: read_json(detections / directory / "metadata.json")["wall_seconds"]
                                   for name, directory in {**INPUTS, "baseline": "baseline_640_c015"}.items()},
              "fusion_seconds": fusion_seconds, "reconstruction_seconds": reconstruction_seconds,
              "wall_seconds": time.perf_counter() - clock,
              "counts": {"baseline_raw": int(available(baseline).sum()),
                         "fused": int(available(raw).sum()), "retained": int(available(clean).sum()),
                         "final": int(available(final).sum())}}
    write_json(out / "prediction_manifest.json", report)
    print("\nPREDICTIONS SAVED:", out)
    print("Counts (not accuracy):", report["counts"])
    print("Ground truth was not accessed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("parity", "infer"))
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--rally")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cfg, weights = verify_frozen()
    if args.mode == "parity":
        parity(cfg)
    else:
        if not args.rally or not args.out:
            parser.error("infer requires --rally and --out")
        # Refuse to generate independent predictions unless cached parity passes.
        parity(cfg)
        run(cfg, weights, args.registry, args.rally, args.out)


if __name__ == "__main__":
    main()
