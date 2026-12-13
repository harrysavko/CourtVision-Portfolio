"""Phase 13.4P: investigate unfiltered WASB heatmaps."""

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .adapter_v2 import (
    load_wasb,
    preprocess_triplet,
    decode_heatmap,
    sha256_file,
)

from . import smoke_real_v1 as baseline


OUTPUT = (
    baseline.ROOT
    / "output/independent_validation"
    / "wasb_heatmap_diagnostic_round_001"
)

EXPECTED_BASELINE = {
    "raw_predictions.csv":
        "9e077b7daaa6c1a43a94f05c337fa41195bacc750c5a542d23046d60f3e146fb",
    "all_candidates.csv":
        "4a510965c752ef308ce39aa9409991f7cc6768e2b1ced6ddfecee34a6b5d2906",
}

THRESHOLDS = [
    0.001,
    0.005,
    0.01,
    0.025,
    0.05,
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.70,
    0.90,
]


def verify_baseline():
    for name, expected in EXPECTED_BASELINE.items():
        actual = sha256_file(baseline.OUTPUT / name)

        if actual != expected:
            raise RuntimeError(
                f"Original experiment changed: {name}"
            )

        print(f"Original experiment PASS: {name}")

    with (
        baseline.OUTPUT / "raw_predictions.csv"
    ).open() as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 9

    assert [int(r["frame"]) for r in rows] == list(
        range(15, 24)
    )

    for row in rows:
        assert row["detected"] == "False"
        assert int(row["candidate_count"]) == 0

        for field in [
            "x", "y", "score", "peak_probability"
        ]:
            assert np.isnan(float(row[field]))

    with (
        baseline.OUTPUT / "all_candidates.csv"
    ).open() as f:
        candidates = list(csv.DictReader(f))

    assert len(candidates) == 0

    print("Original output structural validation: PASS")


def main():
    print("\n=== PHASE 13.4P HEATMAP DIAGNOSTIC ===")

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {OUTPUT}"
        )

    verify_baseline()

    fingerprints = baseline.verify_integrity()

    fingerprints[str(Path(__file__).resolve())] = (
        sha256_file(__file__)
    )

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(0)

    OUTPUT.mkdir(parents=False, exist_ok=False)

    model = load_wasb(
        baseline.CHECKPOINT,
        baseline.EXPECTED_HASHES[baseline.CHECKPOINT],
    )

    assert not model.training

    frames, metadata = baseline.read_frames()

    indices_all = []
    logits_all = []
    probabilities_all = []
    inverse_all = []
    runtime = []

    print("\n=== CAPTURING RAW MODEL OUTPUTS ===")

    for start in range(15, 24, 3):
        indices = list(range(start, start + 3))

        begin = time.perf_counter()

        tensor, inverse = preprocess_triplet(
            [frames[i] for i in indices]
        )

        assert tensor.shape == (1, 9, 288, 512)
        assert torch.isfinite(tensor).all()

        with torch.inference_mode():
            logits = model(tensor)[0]

            assert logits.shape == (1, 3, 288, 512)
            assert torch.isfinite(logits).all()

            probabilities = logits.sigmoid()

        logits_all.append(
            logits[0].cpu().numpy().copy()
        )

        probabilities_all.append(
            probabilities[0].cpu().numpy().copy()
        )

        inverse_all.extend([inverse.copy() for _ in indices])

        indices_all.extend(indices)

        elapsed = time.perf_counter() - begin

        runtime.append({
            "frames": indices,
            "seconds": elapsed,
            "input_min": float(tensor.min()),
            "input_max": float(tensor.max()),
            "input_mean": float(tensor.mean()),
            "input_std": float(tensor.std()),
        })

        print(f"Captured {indices}: {elapsed:.4f}s")

    logits = np.concatenate(logits_all, axis=0)
    probabilities = np.concatenate(
        probabilities_all, axis=0
    )

    assert indices_all == list(range(15, 24))
    assert logits.shape == (9, 288, 512)
    assert probabilities.shape == (9, 288, 512)

    assert np.isfinite(logits).all()
    assert np.isfinite(probabilities).all()
    assert probabilities.min() >= 0
    assert probabilities.max() <= 1

    raw_path = OUTPUT / "raw_heatmaps.npz"

    with raw_path.open("xb") as f:
        np.savez_compressed(
            f,
            frame_indices=np.array(indices_all),
            logits=logits,
            probabilities=probabilities,
            inverse_affines=np.stack(inverse_all),
        )

    raw_hash = sha256_file(raw_path)

    capture_manifest = {
        "phase": "13.4P",
        "experiment": "wasb_heatmap_diagnostic_round_001",
        "purpose": "unfiltered model output diagnosis",
        "original_experiment": str(baseline.OUTPUT),
        "original_prediction_fingerprints": EXPECTED_BASELINE,
        "input_fingerprints": fingerprints,
        "raw_heatmap_sha256": raw_hash,
        "video": metadata,
        "upstream_commit": baseline.UPSTREAM_COMMIT,
        "device": "cpu",
        "torch_threads": 4,
        "torch_interop_threads": 1,
        "opencv_threads": 1,
        "seed": 0,
        "threshold": 0.5,
        "window_size": 3,
        "window_stride": 3,
        "ground_truth_access": False,
        "accuracy_evaluated": False,
        "runtime": runtime,
    }

    baseline.write_json(
        OUTPUT / "capture_manifest.json",
        capture_manifest,
    )

    with (OUTPUT / "capture_fingerprints.sha256").open(
        "x"
    ) as f:
        for name in [
            "raw_heatmaps.npz",
            "capture_manifest.json",
        ]:
            f.write(
                f"{sha256_file(OUTPUT / name)}  {name}\n"
            )

    print("\n=== RAW OUTPUTS SAVED AND FINGERPRINTED ===")
    print(f"SHA-256: {raw_hash}")

    # All further analysis uses the saved immutable cache.
    assert sha256_file(raw_path) == raw_hash

    with np.load(raw_path, allow_pickle=False) as cached:
        probabilities = cached["probabilities"]
        logits = cached["logits"]
        indices = cached["frame_indices"]
        inverses = cached["inverse_affines"]

    summary = []
    threshold_counts = []

    print("\n=== PER-FRAME HEATMAP STATISTICS ===")

    for i, frame in enumerate(indices):
        hm = probabilities[i]
        logit = logits[i]

        y, x = np.unravel_index(
            np.argmax(hm), hm.shape
        )

        original_x, original_y = inverses[i] @ np.array(
            [x, y, 1.0]
        )

        above_threshold = int(
            np.count_nonzero(hm > 0.5)
        )

        candidates = decode_heatmap(
            hm,
            inverses[i],
            metadata["width"],
            metadata["height"],
            threshold=0.5,
        )

        summary.append({
            "frame": int(frame),
            "min_logit": float(logit.min()),
            "max_logit": float(logit.max()),
            "min_probability": float(hm.min()),
            "max_probability": float(hm.max()),
            "mean_probability": float(hm.mean()),
            "p99_probability": float(
                np.percentile(hm, 99)
            ),
            "p999_probability": float(
                np.percentile(hm, 99.9)
            ),
            "peak_model_x": int(x),
            "peak_model_y": int(y),
            "peak_original_x": float(original_x),
            "peak_original_y": float(original_y),
            "pixels_above_0_5": above_threshold,
            "valid_candidates_at_0_5": len(candidates),
        })

        print(
            f"Frame {frame}: "
            f"max={hm.max():.8f} | "
            f"mean={hm.mean():.8f} | "
            f"max_logit={logit.max():.4f} | "
            f"pixels > 0.5={above_threshold} | "
            f"candidates={len(candidates)}"
        )

        for threshold in THRESHOLDS:
            threshold_counts.append({
                "frame": int(frame),
                "threshold": threshold,
                "pixels_above_threshold": int(
                    np.count_nonzero(hm > threshold)
                ),
            })

    baseline.write_csv(
        OUTPUT / "heatmap_statistics.csv",
        summary,
        list(summary[0]),
    )

    baseline.write_csv(
        OUTPUT / "threshold_pixel_counts.csv",
        threshold_counts,
        list(threshold_counts[0]),
    )

    parity = all(
        r["valid_candidates_at_0_5"] == 0
        for r in summary
    )

    diagnostic = {
        "frames": len(summary),
        "global_min_probability": float(
            probabilities.min()
        ),
        "global_max_probability": float(
            probabilities.max()
        ),
        "global_mean_probability": float(
            probabilities.mean()
        ),
        "frames_with_pixels_above_0_5": sum(
            r["pixels_above_0_5"] > 0
            for r in summary
        ),
        "frames_with_valid_candidates_at_0_5": sum(
            r["valid_candidates_at_0_5"] > 0
            for r in summary
        ),
        "original_zero_candidate_parity": parity,
        "thresholds_are_diagnostic_only": True,
        "detector_threshold_changed": False,
        "ground_truth_access": False,
    }

    baseline.write_json(
        OUTPUT / "diagnostic_summary.json",
        diagnostic,
    )

    files = [
        "raw_heatmaps.npz",
        "capture_manifest.json",
        "capture_fingerprints.sha256",
        "heatmap_statistics.csv",
        "threshold_pixel_counts.csv",
        "diagnostic_summary.json",
    ]

    with (OUTPUT / "fingerprints.sha256").open("x") as f:
        for name in files:
            f.write(
                f"{sha256_file(OUTPUT / name)}  {name}\n"
            )

    verify_baseline()

    print("\n=== DIAGNOSTIC SUMMARY ===")
    print(json.dumps(diagnostic, indent=2))

    print(f"\nOutput: {OUTPUT}")
    print("No annotations accessed.")
    print("No detection threshold changed.")
    print("No original results modified.")
    print("\n=== HEATMAP DIAGNOSTIC COMPLETE ===")


if __name__ == "__main__":
    main()
