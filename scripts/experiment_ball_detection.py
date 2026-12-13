"""Isolated real-video ball detection experiments."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import pandas as pd
import torch
import ultralytics
from ultralytics import YOLO


VIDEO = Path("reference_ai/input_videos/input_video.mp4")
WEIGHTS = Path("reference_ai/models/yolo5_last.pt")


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


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--ball-class", type=int, default=None)
    parser.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()

    if not 0 < args.conf <= 1:
        raise ValueError("Invalid confidence threshold")

    if args.limit is not None and args.limit <= 0:
        raise ValueError("Invalid frame limit")

    if not VIDEO.is_file():
        raise FileNotFoundError(VIDEO)

    if not WEIGHTS.is_file():
        raise FileNotFoundError(WEIGHTS)

    if args.out.exists():
        raise FileExistsError(args.out)

    print("=== COURTVISION DETECTION EXPERIMENT ===")
    print("Ultralytics:", ultralytics.__version__)
    print("Torch:", torch.__version__)
    print("MPS available:", torch.backends.mps.is_available())
    print("Weights:", WEIGHTS)

    model = YOLO(str(WEIGHTS))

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

    cap = cv2.VideoCapture(str(VIDEO))

    if not cap.isOpened():
        raise RuntimeError("Unable to open video")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"Video: {width}x{height}, {fps} FPS")
    print("Prediction options:", options)

    args.out.mkdir(parents=True, exist_ok=False)

    candidates = []
    frames = []
    frame_id = 0

    experiment_start = time.perf_counter()

    try:
        while args.limit is None or frame_id < args.limit:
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

    if not frames:
        raise RuntimeError("No frames processed")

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
        "video": str(VIDEO),
        "video_sha256": fingerprint(VIDEO),
        "weights": str(WEIGHTS),
        "weights_sha256": fingerprint(WEIGHTS),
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


if __name__ == "__main__":
    main()
