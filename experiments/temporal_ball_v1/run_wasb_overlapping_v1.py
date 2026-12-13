"""Phase 13.7E: overlapping WASB temporal-context capture.

Footage-only inference.
No annotations, evaluation data, or ground truth are read.
Original models, preprocessing and cached predictions are preserved.
"""

import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .run_wasb_v1 import (
    ROOT,
    CHECKPOINT,
    CHECKPOINT_HASH,
    UPSTREAM_COMMIT,
    THRESHOLDS,
    require,
    verify_sources,
    decode_windows,
    write_json,
    write_fingerprints,
)

from .adapter_v2 import (
    load_wasb,
    preprocess_triplet,
    decode_heatmap,
    sha256_file,
)


DATA = ROOT / "output/independent_validation"

SMOKE_OUT = DATA / "wasb_overlapping_smoke_round_001"

RUNNER_HASH = (
    "854e9d5217247c4806ce6941aae7b1b953cbccfb7a9e90ea032bcd9895d3c922"
)

RALLIES = {
    "independent_001": {
        "start": 15,
        "end": 314,
        "video": Path.home() / "Downloads/alcarazvs.zverev2.mp4",
        "video_sha256":
            "57a22cb2de9864c622bf37dde4ea1338385d53b154d43be47d49efc553a0e15b",
        "manifest_sha256":
            "86a8a049011110fb80cc86d18d9d772b090aeb351aa4ac8fec33a5f373506c32",
        "raw_sha256":
            "a53041211f302241b42b92b37c27dee9714b16d32330fc77be02fe2ae800cefd",
    },
    "independent_002": {
        "start": 180,
        "end": 287,
        "video": Path.home() / "Downloads/alcarazvs.zverev1.mp4",
        "video_sha256":
            "afb2ded4d985b3de9e1759a011792be760ae30439c56415b8fd19d67d7beb4a9",
        "manifest_sha256":
            "fa5d19cb4e0895b7a63569afe956f307ddaccca4ae65c79e8d9f6a834e2f37b0",
        "raw_sha256":
            "7a32920956877cc23f951132971ec2b73e7ba78e3228c7b84cd93c00b75b6128",
    },
}

LOGIT_ATOL = 1e-5
PROBABILITY_ATOL = 1e-6
PARITY_RTOL = 1e-5
COORDINATE_ATOL = 1e-4


def git_snapshot():
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")

    return {
        name: hashlib.sha256(
            subprocess.check_output(
                args, cwd=ROOT, env=env
            )
        ).hexdigest()
        for name, args in {
            "staged": ["git", "diff", "--cached", "--binary"],
            "unstaged": ["git", "diff", "--binary"],
        }.items()
    }


def environment():
    return {
        "python": platform.python_version(),
        "architecture": platform.machine(),
        "torch": str(torch.__version__),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
    }


def configure_runtime():
    require(
        platform.machine() == "arm64",
        "Expected native ARM64",
    )

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(0)


def plan_contexts(start, end):
    require(
        end - start + 1 >= 3,
        "At least three frames required",
    )

    complete = list(range(start, end - 1))

    existing = list(range(start, end - 1, 3))

    additional = sorted(set(complete) - set(existing))

    return complete, existing, additional


def make_windows(starts):
    return [
        {
            "input_frames": list(range(i, i + 3)),
            "retained_frames": list(range(i, i + 3)),
        }
        for i in starts
    ]


def self_test():
    complete, existing, additional = plan_contexts(15, 23)

    require(
        complete == [15, 16, 17, 18, 19, 20, 21],
        "Complete window plan failed",
    )

    require(
        existing == [15, 18, 21],
        "Original window plan failed",
    )

    require(
        additional == [16, 17, 19, 20],
        "Additional window plan failed",
    )

    contexts = np.zeros((9, 3), dtype=int)

    for window in make_windows(complete):
        for channel, frame in enumerate(window["input_frames"]):
            contexts[frame - 15, channel] += 1

    require(contexts.max() == 1, "Duplicate temporal context")

    require(
        contexts.sum(axis=1).tolist()
        == [1, 2, 3, 3, 3, 3, 3, 2, 1],
        "Temporal context count test failed",
    )

    require(
        contexts[0].tolist() == [1, 0, 0],
        "First-frame channel mapping failed",
    )

    require(
        contexts[-1].tolist() == [0, 0, 1],
        "Last-frame channel mapping failed",
    )

    print("Synthetic window and channel checks: PASS")


def verify_rally(rally):
    config = RALLIES[rally]

    cache_dir = DATA / f"wasb_{rally}_round_001"

    manifest_path = cache_dir / "capture_manifest.json"
    raw_path = cache_dir / "raw_heatmaps.npz"

    require(
        sha256_file(manifest_path)
        == config["manifest_sha256"],
        f"{rally}: original manifest changed",
    )

    require(
        sha256_file(raw_path) == config["raw_sha256"],
        f"{rally}: original raw cache changed",
    )

    manifest = json.loads(manifest_path.read_text())

    require(
        manifest["runner"] == "run_wasb_v1"
        and manifest["upstream_commit"] == UPSTREAM_COMMIT
        and manifest["model_parameters"] == 1481427,
        f"{rally}: model provenance mismatch",
    )

    require(
        manifest["raw_heatmap_sha256"]
        == config["raw_sha256"],
        f"{rally}: raw cache provenance mismatch",
    )

    require(
        manifest["ground_truth_access"] is False,
        "Original capture provenance mismatch",
    )

    require(
        manifest["environment"] == environment(),
        f"{rally}: runtime environment changed",
    )

    fingerprints = verify_sources(
        config["video"].resolve(),
        config["video_sha256"],
    )

    require(
        fingerprints == manifest["input_fingerprints"],
        f"{rally}: original source fingerprints differ",
    )

    settings = manifest["settings"]

    require(
        settings["device"] == "cpu"
        and settings["torch_threads"] == 4
        and settings["torch_interop_threads"] == 1
        and settings["opencv_threads"] == 1
        and settings["seed"] == 0
        and settings["regular_stride"] == 3
        and settings["preprocessing"] == "upstream centered affine",
        f"{rally}: original settings mismatch",
    )

    start = config["start"]
    end = config["end"]

    require(
        manifest["video"]["start_frame"] == start
        and manifest["video"]["end_frame"] == end,
        f"{rally}: original frame interval mismatch",
    )

    complete, existing, additional = plan_contexts(
        start, end
    )

    require(
        len(manifest["windows"]) == len(existing),
        f"{rally}: original window count mismatch",
    )

    for actual, expected in zip(
        manifest["windows"],
        make_windows(existing),
    ):
        require(
            actual["input_frames"] == expected["input_frames"]
            and actual["retained_frames"]
            == expected["retained_frames"],
            f"{rally}: original window alignment mismatch",
        )

    with np.load(raw_path, allow_pickle=False) as cache:
        indices = cache["frame_indices"]

    require(
        np.array_equal(indices, np.arange(start, end + 1)),
        f"{rally}: cached frame index mismatch",
    )

    fingerprints[str(manifest_path)] = (
        config["manifest_sha256"]
    )

    fingerprints[str(raw_path)] = config["raw_sha256"]

    return manifest, raw_path, fingerprints


def check_video(cap, manifest):
    require(cap.isOpened(), "Unable to open video")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    original = manifest["video"]

    require(
        width == original["width"]
        and height == original["height"]
        and total == original["reported_total_frames"]
        and abs(fps - original["fps"]) < 1e-9,
        "Video metadata differs from original capture",
    )

    return width, height


def infer_window(model, frames):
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

    raw = logits[0].cpu().numpy().copy()
    maps = probabilities[0].cpu().numpy().copy()

    require(
        raw.dtype == np.float32
        and maps.dtype == np.float32,
        "Unexpected output dtype",
    )

    require(
        np.isfinite(raw).all()
        and np.isfinite(maps).all(),
        "Nonfinite output",
    )

    require(
        maps.min() >= 0 and maps.max() <= 1,
        "Invalid probability range",
    )

    require(
        inverse.shape == (2, 3)
        and np.isfinite(inverse).all(),
        "Invalid inverse affine",
    )

    return raw, maps, inverse


def check_parity(
    raw_path,
    raw,
    maps,
    inverse,
    width,
    height,
):
    """Compare one repeated original triplet with cached outputs."""

    with np.load(raw_path, allow_pickle=False) as cache:
        expected_raw = cache["logits"][:3].copy()
        expected_maps = cache["probabilities"][:3].copy()
        expected_inverses = cache["inverse_affines"][:3].copy()

    require(
        expected_raw.shape == expected_maps.shape
        == (3, 288, 512),
        "Unexpected original cache dimensions",
    )

    require(
        np.allclose(
            raw, expected_raw,
            atol=LOGIT_ATOL,
            rtol=PARITY_RTOL,
        ),
        "Original-window logit parity failed",
    )

    require(
        np.allclose(
            maps, expected_maps,
            atol=PROBABILITY_ATOL,
            rtol=PARITY_RTOL,
        ),
        "Original-window probability parity failed",
    )

    for affine in expected_inverses:
        require(
            np.allclose(
                inverse, affine, atol=1e-12, rtol=0
            ),
            "Original-window affine parity failed",
        )

    decoded_candidates = 0

    # Verify decoding parity at every existing threshold.
    for channel in range(3):
        for threshold in THRESHOLDS:
            old = decode_heatmap(
                expected_maps[channel],
                expected_inverses[channel],
                width,
                height,
                threshold,
            )

            new = decode_heatmap(
                maps[channel],
                inverse,
                width,
                height,
                threshold,
            )

            require(
                len(old) == len(new),
                "Decoded candidate count parity failed",
            )

            for a, b in zip(old, new):
                require(
                    a["component_pixels"]
                    == b["component_pixels"],
                    "Component size parity failed",
                )

                require(
                    np.allclose(
                        [a["x"], a["y"]],
                        [b["x"], b["y"]],
                        atol=COORDINATE_ATOL,
                        rtol=0,
                    ),
                    "Decoded coordinate parity failed",
                )

                require(
                    np.allclose(
                        [
                            a["heatmap_mass"],
                            a["peak_probability"],
                        ],
                        [
                            b["heatmap_mass"],
                            b["peak_probability"],
                        ],
                        atol=1e-5,
                        rtol=PARITY_RTOL,
                    ),
                    "Decoded candidate score parity failed",
                )

            decoded_candidates += len(old)

    return {
        "logits_exact": bool(
            np.array_equal(raw, expected_raw)
        ),
        "probabilities_exact": bool(
            np.array_equal(maps, expected_maps)
        ),
        "max_logit_difference": float(
            np.max(np.abs(raw - expected_raw))
        ),
        "max_probability_difference": float(
            np.max(np.abs(maps - expected_maps))
        ),
        "decoded_candidate_records_verified":
            decoded_candidates,
        "parity_passed": True,
    }


def save_window(
    output,
    rally,
    indices,
    raw,
    maps,
    inverse,
):
    name = f"{rally}_window_{indices[0]:06d}.npz"
    path = output / name

    with path.open("xb") as f:
        np.savez_compressed(
            f,
            input_frames=np.asarray(
                indices, dtype=np.int64
            ),
            logits=raw,
            probabilities=maps,
            inverse_affine=inverse,
        )

    digest = sha256_file(path)

    # Confirm serialization did not change any arrays.
    with np.load(path, allow_pickle=False) as cache:
        require(
            np.array_equal(
                cache["input_frames"],
                np.asarray(indices),
            ),
            "Saved frame indices changed",
        )

        require(
            np.array_equal(cache["logits"], raw)
            and np.array_equal(
                cache["probabilities"], maps
            )
            and np.array_equal(
                cache["inverse_affine"], inverse
            ),
            "Saved window arrays changed",
        )

    return name, digest


def capture_smoke(
    model,
    rally,
    output,
    manifest,
    raw_path,
):
    config = RALLIES[rally]

    start = config["start"]

    windows = make_windows(
        [start, start + 1, start + 2]
    )

    cap = cv2.VideoCapture(
        str(config["video"])
    )

    records = []

    try:
        width, height = check_video(cap, manifest)

        for window, frames, decode_seconds in decode_windows(
            cap, windows, width, height
        ):
            indices = window["input_frames"]

            begin = time.perf_counter()

            raw, maps, inverse = infer_window(
                model, frames
            )

            inference_seconds = (
                time.perf_counter() - begin
            )

            record = {
                "rally": rally,
                "input_frames": indices,
                "decode_seconds": decode_seconds,
                "inference_seconds": inference_seconds,
                "purpose": (
                    "original_window_parity"
                    if indices[0] == start
                    else "additional_temporal_context"
                ),
            }

            if indices[0] == start:
                record["parity"] = check_parity(
                    raw_path,
                    raw,
                    maps,
                    inverse,
                    width,
                    height,
                )

                print(
                    f"{rally}: original-window parity PASS"
                )

                print(
                    json.dumps(
                        record["parity"], indent=2
                    )
                )

            name, digest = save_window(
                output,
                rally,
                indices,
                raw,
                maps,
                inverse,
            )

            record["file"] = name
            record["sha256"] = digest

            record["channel_peak_probabilities"] = [
                float(m.max()) for m in maps
            ]

            records.append(record)

            print(
                f"{rally} | {indices} | "
                f"{inference_seconds:.4f}s | "
                f"{record['purpose']}",
                flush=True,
            )

    finally:
        cap.release()

    require(
        len(records) == 3,
        f"{rally}: incomplete smoke capture",
    )

    return records


def main():
    require(
        not SMOKE_OUT.exists()
        and not SMOKE_OUT.is_symlink(),
        f"Output already exists: {SMOKE_OUT}",
    )

    git_before = git_snapshot()
    script_hash = sha256_file(__file__)

    original_runner = (
        Path(__file__).resolve().parent
        / "run_wasb_v1.py"
    )

    require(
        sha256_file(original_runner) == RUNNER_HASH,
        "Original runner fingerprint changed",
    )

    self_test()
    configure_runtime()

    inputs = {}
    verified = {}

    for rally in RALLIES:
        print(f"\n=== VERIFY INPUTS: {rally} ===")

        manifest, raw_path, fingerprints = (
            verify_rally(rally)
        )

        verified[rally] = (manifest, raw_path)
        inputs.update(fingerprints)

    inputs[str(Path(__file__).resolve())] = script_hash

    print("\n=== LOAD VERIFIED WASB CHECKPOINT ===")

    begin = time.perf_counter()

    model = load_wasb(
        CHECKPOINT,
        CHECKPOINT_HASH,
    )

    load_seconds = time.perf_counter() - begin

    require(
        sum(p.numel() for p in model.parameters())
        == 1481427,
        "Unexpected parameter count",
    )

    require(
        not model.training
        and all(
            p.device.type == "cpu"
            for p in model.parameters()
        ),
        "Unexpected model device or training mode",
    )

    SMOKE_OUT.mkdir(
        parents=False,
        exist_ok=False,
    )

    records = []

    for rally, (manifest, raw_path) in verified.items():
        print(f"\n=== SMOKE CAPTURE: {rally} ===")

        records.extend(
            capture_smoke(
                model,
                rally,
                SMOKE_OUT,
                manifest,
                raw_path,
            )
        )

    require(len(records) == 6, "Unexpected pass count")

    parity = [
        r for r in records
        if r["purpose"] == "original_window_parity"
    ]

    additional = [
        r for r in records
        if r["purpose"] == "additional_temporal_context"
    ]

    require(
        len(parity) == 2
        and all(r["parity"]["parity_passed"] for r in parity),
        "Incomplete original-window parity",
    )

    require(
        len(additional) == 4,
        "Incomplete additional-window capture",
    )

    for path, expected in inputs.items():
        require(
            sha256_file(path) == expected,
            f"Input changed: {path}",
        )

    require(
        git_snapshot() == git_before,
        "Git diff fingerprint changed",
    )

    manifest = {
        "phase": "13.7E.3",
        "experiment": SMOKE_OUT.name,
        "model": "WASB tennis HRNet",
        "upstream_commit": UPSTREAM_COMMIT,
        "model_parameters": 1481427,
        "checkpoint_usage": "local academic evaluation only",
        "ground_truth_access": False,
        "annotation_access": False,
        "accuracy_evaluated": False,
        "production_promotion": False,
        "environment": environment(),
        "settings": {
            "device": "cpu",
            "torch_threads": 4,
            "torch_interop_threads": 1,
            "opencv_threads": 1,
            "seed": 0,
            "window_length": 3,
            "stride": 1,
            "boundary_padding": False,
            "preprocessing": "upstream centered affine",
        },
        "parity_tolerances": {
            "logit_atol": LOGIT_ATOL,
            "probability_atol": PROBABILITY_ATOL,
            "relative_tolerance": PARITY_RTOL,
            "coordinate_atol": COORDINATE_ATOL,
        },
        "checkpoint_load_seconds": load_seconds,
        "forward_passes": len(records),
        "parity_windows": len(parity),
        "additional_windows": len(additional),
        "inference_seconds": sum(
            r["inference_seconds"] for r in records
        ),
        "windows": records,
        "source_fingerprints": inputs,
        "script_sha256": script_hash,
        "git_diff_fingerprints_before": git_before,
        "git_diff_fingerprints_after": git_snapshot(),
    }

    write_json(
        SMOKE_OUT / "capture_manifest.json",
        manifest,
    )

    write_fingerprints(
        SMOKE_OUT,
        "fingerprints.sha256",
        [
            *[r["file"] for r in records],
            "capture_manifest.json",
        ],
    )

    print("\n=== SMOKE TEST SUMMARY ===")
    print("Forward passes:", len(records))
    print("Original-window parity checks:", len(parity))
    print("New overlapping windows:", len(additional))
    print("Reusable new context maps:", len(additional) * 3)
    print("Remaining additional windows:", 268 - len(additional))
    print("Ground truth accessed: No")
    print("Accuracy evaluated: No")
    print("Git diff fingerprints unchanged.")
    print("Output:", SMOKE_OUT)

    print(
        "Manifest SHA-256:",
        sha256_file(SMOKE_OUT / "capture_manifest.json"),
    )

    print("\n=== OVERLAPPING SMOKE TEST COMPLETE ===")


if __name__ == "__main__":
    main()
