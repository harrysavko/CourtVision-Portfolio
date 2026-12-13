"""Phase 13.4O: footage-only pretrained WASB smoke test."""

import csv
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .adapter_v2 import load_wasb, predict_triplet, sha256_file


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = Path(__file__).resolve().parent

VIDEO = Path.home() / "Downloads/alcarazvs.zverev2.mp4"

CHECKPOINT = (
    Path.home()
    / "Library/Application Support/CourtVision"
    / "weights/wasb/wasb_tennis_best.pth.tar"
)

OUTPUT = (
    ROOT / "output/independent_validation/wasb_smoke_round_001"
)

UPSTREAM_COMMIT = "923462cacdeb3353b84ddebdedb3f4b7a8553b0f"

EXPECTED_HASHES = {
    VIDEO: "57a22cb2de9864c622bf37dde4ea1338385d53b154d43be47d49efc553a0e15b",
    CHECKPOINT: "9d391239ab10c733f8e5bfadf16ab72838e7a8ebc88e8ae2038501c03d42b4bb",
    EXPERIMENT / "adapter_v2.py": "2d5a2b89e8787eee02e25533c4d65ce13f19d52c3b712deb2eaac230fa9ac85e",
    EXPERIMENT / "wasb_config.json": "aaf97df05402604b9d3989f74383a2565a0a1feb38ff8a1c00e922e7404b4761",
    EXPERIMENT / "source_manifest.json": "c0d72717ccf793c4b6feda4d635bfb2c4a35dc7ef95219650e12c0305df8dfe7",
    ROOT / "configs/tracking_v1_frozen.json": "e170666084d1d6823427b2a4918edd8a032e707cca08e73a1fe7c248371e3fa2",
}

START = 15
END = 23
THRESHOLD = 0.5
THREADS = 4

PREDICTION_FIELDS = [
    "frame",
    "detected",
    "x",
    "y",
    "score",
    "peak_probability",
    "candidate_count",
]

CANDIDATE_FIELDS = [
    "frame",
    "candidate_rank",
    "selected",
    "x",
    "y",
    "heatmap_mass",
    "peak_probability",
    "component_pixels",
    "model_x",
    "model_y",
]


def write_csv(path, rows, fields):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def verify_integrity():
    fingerprints = {}

    for path, expected in EXPECTED_HASHES.items():
        actual = sha256_file(path)

        if actual != expected:
            raise RuntimeError(f"Fingerprint mismatch: {path}")

        fingerprints[str(path)] = actual
        print(f"Integrity PASS: {path.name}", flush=True)

    with (EXPERIMENT / "source_manifest.json").open() as f:
        source = json.load(f)

    if source["commit"] != UPSTREAM_COMMIT:
        raise RuntimeError("Unexpected upstream revision")

    for entry in source["files"]:
        path = EXPERIMENT / entry["local_path"]
        actual = sha256_file(path)

        if actual != entry["sha256"]:
            raise RuntimeError(f"Vendored source mismatch: {path}")

        fingerprints[str(path)] = actual
        print(f"Upstream source PASS: {path.name}", flush=True)

    fingerprints[str(Path(__file__).resolve())] = sha256_file(__file__)

    return fingerprints


def read_frames():
    cap = cv2.VideoCapture(str(VIDEO))

    if not cap.isOpened():
        raise RuntimeError("Unable to open video")

    frames = {}

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if (width, height) != (1728, 1080):
            raise RuntimeError("Unexpected video dimensions")

        if fps <= 0 or total <= END:
            raise RuntimeError("Invalid video metadata")

        for index in range(END + 1):
            before = cap.get(cv2.CAP_PROP_POS_FRAMES)
            ok, frame = cap.read()
            after = cap.get(cv2.CAP_PROP_POS_FRAMES)

            if not ok or frame is None:
                raise RuntimeError(f"Decode failure: frame {index}")

            if abs(before - index) > 1e-6:
                raise RuntimeError("Unexpected starting frame index")

            if abs(after - (index + 1)) > 1e-6:
                raise RuntimeError("Unexpected ending frame index")

            if frame.shape != (height, width, 3):
                raise RuntimeError("Unexpected frame shape")

            if frame.dtype != np.uint8:
                raise RuntimeError("Unexpected frame dtype")

            if START <= index <= END:
                frames[index] = frame

    finally:
        cap.release()

    if list(frames) != list(range(START, END + 1)):
        raise RuntimeError("Missing or misaligned target frames")

    metadata = {
        "path": str(VIDEO),
        "width": width,
        "height": height,
        "fps": fps,
        "reported_total_frames": total,
        "original_frame_indices": list(frames),
        "indexing": "zero-based sequential decoding",
    }

    return frames, metadata


def main():
    total_start = time.perf_counter()

    print("\n=== PHASE 13.4O REAL-FOOTAGE SMOKE TEST ===")

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing experiment: {OUTPUT}"
        )

    if platform.machine() != "arm64":
        raise RuntimeError("Expected native ARM64 runtime")

    fingerprints = verify_integrity()

    OUTPUT.mkdir(parents=False, exist_ok=False)

    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)

    torch.manual_seed(0)

    print("\n=== LOADING VERIFIED CHECKPOINT ===")

    start = time.perf_counter()

    model = load_wasb(
        CHECKPOINT,
        EXPECTED_HASHES[CHECKPOINT],
    )

    load_seconds = time.perf_counter() - start

    parameters = sum(p.numel() for p in model.parameters())

    assert parameters == 1481427
    assert not model.training
    assert all(p.device.type == "cpu" for p in model.parameters())

    print(f"Model parameters: {parameters:,}")
    print(f"CPU threads: {torch.get_num_threads()}")
    print(f"Checkpoint loading: {load_seconds:.4f} seconds")

    print("\n=== DECODING FOOTAGE ===")

    start = time.perf_counter()
    frames, video_metadata = read_frames()
    decode_seconds = time.perf_counter() - start

    print(f"Decoded {len(frames)} target frames")

    predictions = []
    candidates = []
    triplet_metrics = []

    print("\n=== RUNNING PRETRAINED INFERENCE ===")

    for first in range(START, END + 1, 3):
        indices = list(range(first, first + 3))

        start = time.perf_counter()

        result = predict_triplet(
            model,
            [frames[index] for index in indices],
            indices,
            threshold=THRESHOLD,
        )

        seconds = time.perf_counter() - start

        if [row["frame"] for row in result] != indices:
            raise RuntimeError("Adapter returned incorrect frame indices")

        triplet_metrics.append({
            "frame_indices": indices,
            "seconds": seconds,
        })

        for row in result:
            predictions.append({
                field: row[field]
                for field in PREDICTION_FIELDS
            })

            for rank, candidate in enumerate(
                row["candidates"], start=1
            ):
                candidates.append({
                    "frame": row["frame"],
                    "candidate_rank": rank,
                    "selected": rank == 1,
                    **candidate,
                })

        print(
            f"Triplet {indices}: completed in "
            f"{seconds:.4f} seconds",
            flush=True,
        )

    if [row["frame"] for row in predictions] != list(
        range(START, END + 1)
    ):
        raise RuntimeError("Incorrect prediction frame alignment")

    print("\n=== SAVING RAW OUTPUTS ===")

    prediction_path = OUTPUT / "raw_predictions.csv"
    candidate_path = OUTPUT / "all_candidates.csv"

    write_csv(
        prediction_path,
        predictions,
        PREDICTION_FIELDS,
    )

    write_csv(
        candidate_path,
        candidates,
        CANDIDATE_FIELDS,
    )

    prediction_hashes = {
        path.name: sha256_file(path)
        for path in [prediction_path, candidate_path]
    }

    inference_seconds = sum(
        row["seconds"] for row in triplet_metrics
    )

    runtime = {
        "checkpoint_load_seconds": load_seconds,
        "video_decode_seconds": decode_seconds,
        "triplets": triplet_metrics,
        "triplet_count": len(triplet_metrics),
        "inference_seconds": inference_seconds,
        "seconds_per_target_frame": inference_seconds / 9,
        "effective_inference_fps": 9 / inference_seconds,
        "elapsed_seconds_before_metadata_write": (
            time.perf_counter() - total_start
        ),
    }

    write_json(OUTPUT / "runtime_metrics.json", runtime)

    manifest = {
        "experiment": "wasb_smoke_round_001",
        "phase": "13.4O",
        "model": "WASB tennis HRNet",
        "upstream_repository": "https://github.com/nttcom/WASB-SBDT",
        "upstream_commit": UPSTREAM_COMMIT,
        "checkpoint_source": (
            "https://drive.google.com/file/d/"
            "14AeyIOCQ2UaQmbZLNQJa1H_eSwxUXk7z/view"
        ),
        "checkpoint_loading": {
            "weights_only": True,
            "strict": True,
            "device": "cpu",
        },
        "checkpoint_usage": "local academic evaluation only",
        "checkpoint_redistribution_rights": "unverified",
        "training_footage_overlap": "unverified",
        "model_parameters": parameters,
        "video": video_metadata,
        "settings": {
            "device": "cpu",
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "opencv_threads": cv2.getNumThreads(),
            "threshold": THRESHOLD,
            "threshold_operator": ">",
            "input_width": 512,
            "input_height": 288,
            "preprocessing": "upstream centered affine",
            "window_size": 3,
            "window_stride": 3,
            "candidate_selection": "maximum heatmap mass",
            "score_is_calibrated_probability": False,
            "interpolation": False,
            "reconstruction": False,
            "temporal_recovery": False,
            "background_suppression": False,
            "ground_truth_access": False,
        },
        "environment": {
            "python": platform.python_version(),
            "architecture": platform.machine(),
            "torch": torch.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "input_fingerprints": fingerprints,
        "prediction_fingerprints": prediction_hashes,
        "prediction_rows": len(predictions),
        "candidate_rows": len(candidates),
        "accuracy_evaluated": False,
    }

    write_json(OUTPUT / "inference_manifest.json", manifest)

    files = [
        "raw_predictions.csv",
        "all_candidates.csv",
        "inference_manifest.json",
        "runtime_metrics.json",
    ]

    with (OUTPUT / "fingerprints.sha256").open("x") as f:
        for name in files:
            f.write(f"{sha256_file(OUTPUT / name)}  {name}\n")

    for name, expected in prediction_hashes.items():
        assert sha256_file(OUTPUT / name) == expected

    print("\n=== SAVED AND FINGERPRINTED ===")
    print(f"Prediction rows: {len(predictions)}")
    print(f"Candidate rows: {len(candidates)}")

    detected = sum(row["detected"] for row in predictions)

    print(f"Detected frames: {detected}/9")
    print(f"Missing frames: {9 - detected}/9")
    print(f"Inference seconds: {inference_seconds:.4f}")
    print(f"Effective inference FPS: {9 / inference_seconds:.4f}")

    for name, digest in prediction_hashes.items():
        print(f"{name}: {digest}")

    print(f"\nSaved to: {OUTPUT}")
    print("No annotations accessed.")
    print("No accuracy evaluation performed.")
    print("No visual inspection performed.")
    print("\n=== SMOKE TEST EXECUTION COMPLETE ===")


if __name__ == "__main__":
    main()
