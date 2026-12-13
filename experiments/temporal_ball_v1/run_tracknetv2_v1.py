"""Reusable footage-only TrackNetV2 inference with cached heatmaps."""

import argparse
import csv
import json
import math
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .adapter_v2 import (
    preprocess_triplet,
    decode_heatmap,
    sha256_file,
)


from .tracknetv2_adapter_v1 import (
    CHECKPOINT,
    CHECKPOINT_HASH,
    load_tracknetv2,
    verify_tracknet_sources,
)


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = Path(__file__).resolve().parent


UPSTREAM_COMMIT = "923462cacdeb3353b84ddebdedb3f4b7a8553b0f"

EXPECTED = {
    CHECKPOINT: CHECKPOINT_HASH,
    EXPERIMENT / "adapter_v2.py":
        "2d5a2b89e8787eee02e25533c4d65ce13f19d52c3b712deb2eaac230fa9ac85e",
    EXPERIMENT / "wasb_config.json":
        "aaf97df05402604b9d3989f74383a2565a0a1feb38ff8a1c00e922e7404b4761",
    EXPERIMENT / "source_manifest.json":
        "c0d72717ccf793c4b6feda4d635bfb2c4a35dc7ef95219650e12c0305df8dfe7",
    ROOT / "configs/tracking_v1_frozen.json":
        "e170666084d1d6823427b2a4918edd8a032e707cca08e73a1fe7c248371e3fa2",
}

THRESHOLDS = [0.05, 0.10, 0.20, 0.30, 0.50]

PREDICTION_FIELDS = [
    "threshold", "frame", "detected",
    "x", "y", "score",
    "peak_probability", "candidate_count",
]

CANDIDATE_FIELDS = [
    "threshold", "frame", "candidate_rank",
    "selected", "x", "y", "heatmap_mass",
    "peak_probability", "component_pixels",
    "model_x", "model_y",
]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def write_csv(path, rows, fields):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def write_fingerprints(directory, filename, names):
    with (directory / filename).open("x") as f:
        for name in names:
            f.write(
                f"{sha256_file(directory / name)}  {name}\n"
            )


def plan_windows(start, end, total):
    """Return real triplets and the frames retained from each."""
    if not (total >= 3 and 0 <= start <= end < total):
        raise ValueError("Invalid video interval")

    n = end - start + 1
    windows = []

    if n < 3:
        first = min(start, total - 3)
        windows.append({
            "input_frames": list(range(first, first + 3)),
            "retained_frames": list(range(start, end + 1)),
        })
    else:
        complete = n // 3

        for i in range(complete):
            first = start + 3 * i
            frames = list(range(first, first + 3))

            windows.append({
                "input_frames": frames,
                "retained_frames": frames.copy(),
            })

        remainder = n % 3

        if remainder:
            windows.append({
                "input_frames": list(range(end - 2, end + 1)),
                "retained_frames": list(
                    range(end - remainder + 1, end + 1)
                ),
            })

    retained = [
        frame
        for window in windows
        for frame in window["retained_frames"]
    ]

    require(
        retained == list(range(start, end + 1)),
        "Window planning alignment failure",
    )

    for window in windows:
        indices = window["input_frames"]

        require(
            len(indices) == 3
            and indices == list(range(indices[0], indices[0] + 3)),
            "Nonconsecutive window",
        )

        require(
            min(indices) >= 0 and max(indices) < total,
            "Window exceeds video bounds",
        )

        require(
            set(window["retained_frames"]).issubset(indices),
            "Retained frame not in window",
        )

    return windows


def verify_sources(video, video_hash):
    expected = dict(EXPECTED)

    expected.update(verify_tracknet_sources())

    expected[EXPERIMENT / "tracknetv2_adapter_v1.py"] = (
        "2e212e577b4aba7720fd6eaf77a79d9da666854dbc6c1fb94f2ceedba3b048c9"
    )

    expected[EXPERIMENT / "run_wasb_v1.py"] = (
        "854e9d5217247c4806ce6941aae7b1b953cbccfb7a9e90ea032bcd9895d3c922"
    )
    expected[video] = video_hash

    manifest = json.loads(
        (EXPERIMENT / "source_manifest.json").read_text()
    )

    require(
        manifest["commit"] == UPSTREAM_COMMIT,
        "Unexpected upstream revision",
    )

    for entry in manifest["files"]:
        expected[EXPERIMENT / entry["local_path"]] = (
            entry["sha256"]
        )

    for path, digest in expected.items():
        require(
            sha256_file(path) == digest,
            f"Input fingerprint mismatch: {path}",
        )

        print(f"Integrity PASS: {path.name}")

    expected[Path(__file__).resolve()] = sha256_file(__file__)

    return {str(p): h for p, h in expected.items()}


def decode_windows(cap, windows, width, height):
    """Sequentially decode, retaining at most three video frames."""
    cursor = 0
    buffer = {}

    for window in windows:
        indices = window["input_frames"]
        decode_start = time.perf_counter()

        while cursor <= indices[-1]:
            before = cap.get(cv2.CAP_PROP_POS_FRAMES)
            ok, frame = cap.read()
            after = cap.get(cv2.CAP_PROP_POS_FRAMES)

            require(
                ok and frame is not None,
                f"Decode failure at frame {cursor}",
            )

            require(
                abs(before - cursor) <= 1e-6
                and abs(after - cursor - 1) <= 1e-6,
                "Video frame alignment failure",
            )

            require(
                frame.shape == (height, width, 3)
                and frame.dtype == np.uint8,
                "Invalid video frame",
            )

            if cursor >= indices[0]:
                buffer[cursor] = frame

            for old in list(buffer):
                if old < cursor - 2:
                    del buffer[old]

            cursor += 1

        require(
            all(i in buffer for i in indices),
            "Missing buffered frame",
        )

        decode_seconds = time.perf_counter() - decode_start

        yield (
            window,
            [buffer[i] for i in indices],
            decode_seconds,
        )


def decode_cached(output, width, height):
    """Decode all thresholds using fingerprinted cached maps."""
    path = output / "raw_heatmaps.npz"

    with np.load(path, allow_pickle=False) as cache:
        frames = cache["frame_indices"]
        probabilities = cache["probabilities"]
        inverses = cache["inverse_affines"]

    predictions = []
    candidates_all = []
    summaries = []

    for threshold in THRESHOLDS:
        detected = 0
        candidate_total = 0
        multiple = 0

        for i, frame in enumerate(frames):
            candidates = decode_heatmap(
                probabilities[i],
                inverses[i],
                width,
                height,
                threshold=threshold,
            )

            best = candidates[0] if candidates else None

            detected += int(best is not None)
            candidate_total += len(candidates)
            multiple += int(len(candidates) > 1)

            predictions.append({
                "threshold": threshold,
                "frame": int(frame),
                "detected": best is not None,
                "x": best["x"] if best else math.nan,
                "y": best["y"] if best else math.nan,
                "score": (
                    best["heatmap_mass"] if best else math.nan
                ),
                "peak_probability": (
                    best["peak_probability"] if best else math.nan
                ),
                "candidate_count": len(candidates),
            })

            for rank, candidate in enumerate(
                candidates, start=1
            ):
                require(
                    0 <= candidate["x"] < width
                    and 0 <= candidate["y"] < height,
                    "Candidate out of bounds",
                )

                require(
                    candidate["peak_probability"] > threshold,
                    "Candidate violates threshold",
                )

                candidates_all.append({
                    "threshold": threshold,
                    "frame": int(frame),
                    "candidate_rank": rank,
                    "selected": rank == 1,
                    **candidate,
                })

        summaries.append({
            "threshold": threshold,
            "frames": len(frames),
            "detected_frames": detected,
            "missing_frames": len(frames) - detected,
            "coverage_pct": 100 * detected / len(frames),
            "total_candidates": candidate_total,
            "frames_with_multiple_candidates": multiple,
        })

    require(
        len(predictions) == len(frames) * len(THRESHOLDS),
        "Prediction row count mismatch",
    )

    require(
        len({
            (r["threshold"], r["frame"])
            for r in predictions
        }) == len(predictions),
        "Duplicate predictions",
    )

    require(
        sum(r["candidate_count"] for r in predictions)
        == len(candidates_all),
        "Candidate count mismatch",
    )

    write_csv(
        output / "threshold_predictions.csv",
        predictions,
        PREDICTION_FIELDS,
    )

    write_csv(
        output / "threshold_candidates.csv",
        candidates_all,
        CANDIDATE_FIELDS,
    )

    write_csv(
        output / "threshold_summary.csv",
        summaries,
        list(summaries[0]),
    )

    return summaries


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--video-sha256", required=True)
    parser.add_argument("--start", required=True, type=int)
    parser.add_argument("--end", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)

    args = parser.parse_args()

    video = args.video.expanduser().resolve()
    output = args.output.resolve()

    require(
        not output.exists(),
        f"Refusing to overwrite: {output}",
    )

    require(
        platform.machine() == "arm64",
        "Expected native ARM64",
    )

    total_start = time.perf_counter()

    print("\n=== REUSABLE TRACKNETV2 INFERENCE ===")

    fingerprints = verify_sources(
        video, args.video_sha256.lower()
    )

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(0)

    start = time.perf_counter()
    model = load_tracknetv2(CHECKPOINT, CHECKPOINT_HASH)
    load_seconds = time.perf_counter() - start

    parameters = sum(p.numel() for p in model.parameters())

    require(parameters == 11334147, "Parameter count changed")
    require(not model.training, "Model not in evaluation mode")

    require(
        all(p.device.type == "cpu" for p in model.parameters()),
        "Model not on CPU",
    )

    cap = cv2.VideoCapture(str(video))

    try:
        require(cap.isOpened(), "Unable to open video")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        require(
            width > 0 and height > 0
            and math.isfinite(fps) and fps > 0,
            "Invalid video metadata",
        )

        windows = plan_windows(args.start, args.end, total)
        n = args.end - args.start + 1

        output.mkdir(parents=False, exist_ok=False)

        logits_all = np.empty(
            (n, 288, 512), dtype=np.float32
        )

        probabilities_all = np.empty_like(logits_all)
        inverses_all = np.empty((n, 2, 3), dtype=np.float64)

        filled = np.zeros(n, dtype=bool)
        timings = []

        print(f"Target frames: {args.start}–{args.end}")
        print(f"Video dimensions: {width} x {height}")
        print(f"Forward passes planned: {len(windows)}")

        for window, frames, decode_seconds in decode_windows(
            cap, windows, width, height
        ):
            begin = time.perf_counter()

            tensor, inverse = preprocess_triplet(frames)

            require(
                tensor.shape == (1, 9, 288, 512)
                and bool(torch.isfinite(tensor).all()),
                "Invalid model input",
            )

            with torch.inference_mode():
                logits = model(tensor)[0]

                require(
                    logits.shape == (1, 3, 288, 512)
                    and bool(torch.isfinite(logits).all()),
                    "Invalid model output",
                )

                probabilities = logits.sigmoid()

            raw = logits[0].cpu().numpy()
            maps = probabilities[0].cpu().numpy()

            for frame in window["retained_frames"]:
                channel = window["input_frames"].index(frame)
                row = frame - args.start

                require(not filled[row], "Duplicate output frame")

                logits_all[row] = raw[channel]
                probabilities_all[row] = maps[channel]
                inverses_all[row] = inverse
                filled[row] = True

            seconds = time.perf_counter() - begin

            timings.append({
                **window,
                "decode_seconds": decode_seconds,
                "inference_seconds": seconds,
            })

            print(
                f"Window {window['input_frames']} | "
                f"retain {window['retained_frames']} | "
                f"{seconds:.4f}s",
                flush=True,
            )

    finally:
        cap.release()

    require(filled.all(), "Missing model output frames")

    require(
        np.isfinite(logits_all).all()
        and np.isfinite(probabilities_all).all(),
        "Nonfinite cached heatmaps",
    )

    require(
        probabilities_all.min() >= 0
        and probabilities_all.max() <= 1,
        "Invalid probability range",
    )

    raw_path = output / "raw_heatmaps.npz"

    with raw_path.open("xb") as f:
        np.savez_compressed(
            f,
            frame_indices=np.arange(args.start, args.end + 1),
            logits=logits_all,
            probabilities=probabilities_all,
            inverse_affines=inverses_all,
        )

    raw_hash = sha256_file(raw_path)

    # Release the original arrays before reopening the cache.
    del logits_all, probabilities_all, inverses_all

    inference_seconds = sum(
        row["inference_seconds"] for row in timings
    )

    manifest = {
        "runner": "run_tracknetv2_v1",
        "model": "TrackNetV2 tennis",
        "model_parameters": parameters,
        "upstream_commit": UPSTREAM_COMMIT,
        "input_fingerprints": fingerprints,
        "raw_heatmap_sha256": raw_hash,
        "video": {
            "path": str(video),
            "sha256": args.video_sha256.lower(),
            "width": width,
            "height": height,
            "fps": fps,
            "reported_total_frames": total,
            "start_frame": args.start,
            "end_frame": args.end,
        },
        "windows": timings,
        "settings": {
            "device": "cpu",
            "torch_threads": 4,
            "torch_interop_threads": 1,
            "opencv_threads": 1,
            "seed": 0,
            "thresholds": THRESHOLDS,
            "threshold_operator": ">",
            "preprocessing": "upstream centered affine",
            "regular_stride": 3,
            "tail_policy": "overlapping final real triplet",
            "short_interval_policy": "real video context",
            "selection": "maximum heatmap mass",
            "interpolation": False,
            "temporal_recovery": False,
            "background_suppression": False,
            "checkpoint_loading": "strict weights_only CPU",
        },
        "environment": {
            "python": platform.python_version(),
            "architecture": platform.machine(),
            "torch": str(torch.__version__),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "checkpoint_usage": "local academic evaluation only",
        "checkpoint_redistribution_rights": "unverified",
        "third_party_source_redistribution_rights": "unverified",
        "training_footage_overlap": "unverified",
        "ground_truth_access": False,
        "accuracy_evaluated": False,
        "production_threshold_selected": False,
        "checkpoint_load_seconds": load_seconds,
        "forward_passes": len(windows),
        "inference_seconds": inference_seconds,
        "effective_inference_fps": n / inference_seconds,
    }

    write_json(output / "capture_manifest.json", manifest)

    write_fingerprints(
        output,
        "capture_fingerprints.sha256",
        ["raw_heatmaps.npz", "capture_manifest.json"],
    )

    print("\nRaw heatmaps saved and fingerprinted.")
    print("Raw SHA-256:", raw_hash)

    require(
        sha256_file(raw_path) == raw_hash,
        "Raw cache fingerprint mismatch",
    )

    begin = time.perf_counter()

    summaries = decode_cached(output, width, height)

    decode_seconds = time.perf_counter() - begin

    runtime = {
        "checkpoint_load_seconds": load_seconds,
        "video_decode_seconds": sum(
            row["decode_seconds"] for row in timings
        ),
        "inference_seconds": inference_seconds,
        "threshold_decode_seconds": decode_seconds,
        "forward_passes": len(windows),
        "target_frames": n,
        "effective_inference_fps": n / inference_seconds,
        "elapsed_before_final_metadata_seconds": (
            time.perf_counter() - total_start
        ),
    }

    write_json(output / "runtime_metrics.json", runtime)

    for path, expected in fingerprints.items():
        require(
            sha256_file(path) == expected,
            f"Input changed: {path}",
        )

    require(
        sha256_file(raw_path) == raw_hash,
        "Raw cache changed during decoding",
    )

    write_fingerprints(
        output,
        "fingerprints.sha256",
        [
            "raw_heatmaps.npz",
            "capture_manifest.json",
            "capture_fingerprints.sha256",
            "threshold_predictions.csv",
            "threshold_candidates.csv",
            "threshold_summary.csv",
            "runtime_metrics.json",
        ],
    )

    print("\n=== THRESHOLD SUMMARY ===")

    for row in summaries:
        print(
            f"Threshold {row['threshold']:.2f}: "
            f"{row['detected_frames']}/{n} detected | "
            f"{row['total_candidates']} candidates"
        )

    print("\n=== REUSABLE INFERENCE COMPLETE ===")
    print("Forward passes:", len(windows))
    print("Target frames:", n)
    print("Ground truth accessed: No")
    print("Accuracy evaluated: No")
    print("Output:", output)


if __name__ == "__main__":
    main()
