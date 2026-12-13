"""Phase 13.4Q: cached threshold and visual diagnosis."""

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .adapter_v2 import decode_heatmap, sha256_file
from . import smoke_real_v1 as baseline
from .diagnose_heatmaps_v1 import verify_baseline


ROOT = baseline.ROOT

CACHE = (
    ROOT / "output/independent_validation"
    / "wasb_heatmap_diagnostic_round_001"
)

OUTPUT = (
    ROOT / "output/independent_validation"
    / "wasb_cached_diagnostic_round_001"
)

EXPECTED_CACHE_HASH = (
    "62044b1c117e4446f82158f0380fe57fcc"
    "5adc086ec3e72df2affba73e33fb02"
)

THRESHOLDS = [0.05, 0.10, 0.20, 0.30, 0.50]


def verify_hashes(directory, filename):
    with (directory / filename).open() as f:
        for line in f:
            expected, name = line.strip().split(maxsplit=1)

            actual = sha256_file(directory / name)

            if actual != expected:
                raise RuntimeError(f"Fingerprint mismatch: {name}")

            print(f"Integrity PASS: {name}")


def write_fingerprints(filename, names):
    with (OUTPUT / filename).open("x") as f:
        for name in names:
            digest = sha256_file(OUTPUT / name)
            f.write(f"{digest}  {name}\n")


def write_png(name, image):
    success, encoded = cv2.imencode(".png", image)

    if not success:
        raise RuntimeError(f"PNG encoding failed: {name}")

    with (OUTPUT / name).open("xb") as f:
        f.write(encoded.tobytes())


def add_label(image, text, y=26):
    cv2.putText(
        image, text, (12, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60, (0, 0, 0), 4, cv2.LINE_AA,
    )

    cv2.putText(
        image, text, (12, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60, (255, 255, 255), 1, cv2.LINE_AA,
    )


def contact_sheet(panels):
    assert len(panels) == 9

    return np.vstack([
        np.hstack(panels[i:i+3])
        for i in range(0, 9, 3)
    ])


def main():
    print("\n=== PHASE 13.4Q CACHED DIAGNOSTIC ===")

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {OUTPUT}"
        )

    verify_baseline()

    input_hashes = baseline.verify_integrity()

    verify_hashes(CACHE, "fingerprints.sha256")

    raw_path = CACHE / "raw_heatmaps.npz"

    assert sha256_file(raw_path) == EXPECTED_CACHE_HASH

    with np.load(raw_path, allow_pickle=False) as cached:
        probabilities = cached["probabilities"]
        indices = cached["frame_indices"]
        inverses = cached["inverse_affines"]

    assert indices.tolist() == list(range(15, 24))
    assert probabilities.shape == (9, 288, 512)
    assert inverses.shape == (9, 2, 3)
    assert np.isfinite(probabilities).all()
    assert np.isfinite(inverses).all()
    assert probabilities.min() >= 0
    assert probabilities.max() <= 1

    OUTPUT.mkdir(parents=False, exist_ok=False)

    predictions = []
    all_candidates = []
    peaks = []
    summaries = []

    print("\n=== CACHED HEATMAP PEAKS ===")

    for i, frame in enumerate(indices):
        hm = probabilities[i]

        my, mx = np.unravel_index(
            np.argmax(hm), hm.shape
        )

        x, y = inverses[i] @ np.array([
            mx, my, 1.0
        ])

        assert 0 <= x < 1728
        assert 0 <= y < 1080

        peaks.append({
            "frame": int(frame),
            "x": float(x),
            "y": float(y),
            "peak_probability": float(hm.max()),
        })

    print("\n=== CACHED THRESHOLD SWEEP ===")

    for threshold in THRESHOLDS:
        detected = 0
        candidate_total = 0
        multiple_candidates = 0

        for i, frame in enumerate(indices):
            candidates = decode_heatmap(
                probabilities[i],
                inverses[i],
                1728,
                1080,
                threshold=threshold,
            )

            best = candidates[0] if candidates else None

            detected += int(best is not None)
            candidate_total += len(candidates)
            multiple_candidates += int(len(candidates) > 1)

            predictions.append({
                "threshold": threshold,
                "frame": int(frame),
                "detected": best is not None,
                "x": best["x"] if best else math.nan,
                "y": best["y"] if best else math.nan,
                "score": (
                    best["heatmap_mass"]
                    if best else math.nan
                ),
                "peak_probability": (
                    best["peak_probability"]
                    if best else math.nan
                ),
                "candidate_count": len(candidates),
            })

            for rank, candidate in enumerate(
                candidates, start=1
            ):
                assert 0 <= candidate["x"] < 1728
                assert 0 <= candidate["y"] < 1080
                assert candidate["peak_probability"] > threshold

                all_candidates.append({
                    "threshold": threshold,
                    "frame": int(frame),
                    "candidate_rank": rank,
                    "selected": rank == 1,
                    **candidate,
                })

        summaries.append({
            "threshold": threshold,
            "frames": 9,
            "detected_frames": detected,
            "missing_frames": 9 - detected,
            "coverage": detected / 9,
            "total_candidates": candidate_total,
            "frames_with_multiple_candidates": (
                multiple_candidates
            ),
        })

        print(
            f"Threshold {threshold:.2f}: "
            f"detected={detected}/9 | "
            f"candidates={candidate_total} | "
            f"multiple={multiple_candidates}"
        )

    assert len(predictions) == 45
    assert len({
        (r["threshold"], r["frame"])
        for r in predictions
    }) == 45

    assert summaries[-1]["total_candidates"] == 0

    assert sum(
        r["candidate_count"] for r in predictions
    ) == len(all_candidates)

    baseline.write_csv(
        OUTPUT / "threshold_predictions.csv",
        predictions,
        list(predictions[0]),
    )

    baseline.write_csv(
        OUTPUT / "threshold_candidates.csv",
        all_candidates,
        ["threshold"] + baseline.CANDIDATE_FIELDS,
    )

    baseline.write_csv(
        OUTPUT / "threshold_summary.csv",
        summaries,
        list(summaries[0]),
    )

    baseline.write_csv(
        OUTPUT / "raw_peaks.csv",
        peaks,
        list(peaks[0]),
    )

    manifest = {
        "phase": "13.4Q",
        "source_cache": str(raw_path),
        "source_cache_sha256": EXPECTED_CACHE_HASH,
        "input_fingerprints": input_hashes,
        "runner_sha256": sha256_file(__file__),
        "thresholds": THRESHOLDS,
        "frames": indices.tolist(),
        "candidate_selection": "maximum heatmap mass",
        "model_forward_passes": 0,
        "ground_truth_access": False,
        "accuracy_evaluated": False,
        "production_threshold_changed": False,
        "diagnostic_thresholds_only": True,
    }

    baseline.write_json(
        OUTPUT / "diagnostic_manifest.json",
        manifest,
    )

    prediction_files = [
        "threshold_predictions.csv",
        "threshold_candidates.csv",
        "threshold_summary.csv",
        "raw_peaks.csv",
        "diagnostic_manifest.json",
    ]

    write_fingerprints(
        "prediction_fingerprints.sha256",
        prediction_files,
    )

    print("\n=== PREDICTIONS SAVED AND FINGERPRINTED ===")

    verify_hashes(
        OUTPUT, "prediction_fingerprints.sha256"
    )

    # Visual inspection begins only after prediction
    # files have been saved and fingerprinted.

    with (OUTPUT / "raw_peaks.csv").open() as f:
        peaks = list(csv.DictReader(f))

    with (OUTPUT / "threshold_predictions.csv").open() as f:
        saved_predictions = list(csv.DictReader(f))

    selected = {
        (float(r["threshold"]), int(r["frame"])): r
        for r in saved_predictions
    }

    frames, metadata = baseline.read_frames()

    assert metadata["width"] == 1728
    assert metadata["height"] == 1080

    raw_panels = []
    overlay_panels = []
    crop_panels = []

    print("\n=== GENERATING VISUAL DIAGNOSTICS ===")

    for i, row in enumerate(peaks):
        index = int(row["frame"])
        x = float(row["x"])
        y = float(row["y"])
        probability = float(row["peak_probability"])

        frame = frames[index]
        center = (round(x), round(y))

        label = (
            f"Frame {index} | "
            f"peak={probability:.4f}"
        )

        # Unmodified footage apart from the header.
        raw = cv2.resize(
            frame, (864, 540),
            interpolation=cv2.INTER_AREA,
        )

        add_label(raw, label)
        raw_panels.append(raw)

        # Map cached heatmap into original video space.
        heatmap = cv2.warpAffine(
            probabilities[i],
            inverses[i],
            (1728, 1080),
            flags=cv2.INTER_LINEAR,
        )

        # Fixed probability scale across all frames.
        intensity = np.clip(
            heatmap / 0.5, 0, 1
        )

        color_map = cv2.applyColorMap(
            (intensity * 255).astype(np.uint8),
            cv2.COLORMAP_TURBO,
        )

        alpha = np.minimum(
            intensity * 0.85, 0.75
        )[..., None]

        overlay = np.clip(
            frame.astype(np.float32) * (1 - alpha)
            + color_map.astype(np.float32) * alpha,
            0, 255,
        ).astype(np.uint8)

        # Yellow: global heatmap maximum.
        cv2.circle(
            overlay, center, 13,
            (0, 255, 255), 2,
        )

        # Cyan: top-ranked candidate at threshold 0.05.
        low = selected[(0.05, index)]

        if low["detected"] == "True":
            point = (
                round(float(low["x"])),
                round(float(low["y"])),
            )

            cv2.drawMarker(
                overlay, point, (255, 255, 0),
                cv2.MARKER_CROSS, 28, 2,
            )

        # Green: top-ranked candidate at threshold 0.10.
        medium = selected[(0.10, index)]

        if medium["detected"] == "True":
            point = (
                round(float(medium["x"])),
                round(float(medium["y"])),
            )

            cv2.circle(
                overlay, point, 20,
                (0, 255, 0), 2,
            )

        overlay = cv2.resize(
            overlay, (864, 540),
            interpolation=cv2.INTER_AREA,
        )

        add_label(overlay, label)
        add_label(
            overlay,
            "Yellow: peak | Cyan: 0.05 | Green: 0.10",
            y=510,
        )

        overlay_panels.append(overlay)

        # Magnified original footage around raw peak.
        size = 160

        left = max(
            0, min(center[0] - size // 2, 1728 - size)
        )

        top = max(
            0, min(center[1] - size // 2, 1080 - size)
        )

        crop = frame[
            top:top + size,
            left:left + size
        ].copy()

        crop = cv2.resize(
            crop, (480, 480),
            interpolation=cv2.INTER_NEAREST,
        )

        relative = (
            (center[0] - left) * 3,
            (center[1] - top) * 3,
        )

        cv2.circle(
            crop, relative, 22,
            (0, 255, 255), 2,
        )

        add_label(crop, label)

        add_label(
            crop,
            "Original pixels enlarged 3x",
            y=460,
        )

        crop_panels.append(crop)

        print(f"Frame {index}: visual panels generated")

    write_png(
        "original_frames.png",
        contact_sheet(raw_panels),
    )

    write_png(
        "heatmap_overlays.png",
        contact_sheet(overlay_panels),
    )

    write_png(
        "peak_closeups.png",
        contact_sheet(crop_panels),
    )

    visual_files = [
        "original_frames.png",
        "heatmap_overlays.png",
        "peak_closeups.png",
    ]

    write_fingerprints(
        "visual_fingerprints.sha256",
        visual_files,
    )

    verify_hashes(
        OUTPUT, "prediction_fingerprints.sha256"
    )

    verify_hashes(
        OUTPUT, "visual_fingerprints.sha256"
    )

    assert sha256_file(raw_path) == EXPECTED_CACHE_HASH

    verify_baseline()

    print("\n=== PHASE 13.4Q COMPLETE ===")
    print(f"Prediction rows: {len(predictions)}")
    print(f"Candidate rows: {len(all_candidates)}")
    print("Additional forward passes: 0")
    print("Annotations accessed: No")
    print("Production threshold changed: No")
    print("Original results modified: No")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
