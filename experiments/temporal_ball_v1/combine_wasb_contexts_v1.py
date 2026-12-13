"""Phase 13.7E.5: annotation-free cached heatmap combination."""

from pathlib import Path
from functools import lru_cache
import hashlib
import json
import os
import subprocess
import time

import cv2
import numpy as np
import pandas as pd

from .adapter_v2 import decode_heatmap


ROOT = Path("output/independent_validation")
OUT = ROOT / "wasb_context_combination_round_001"
SMOKE = ROOT / "wasb_overlapping_smoke_round_001"

METHODS = ("original", "middle", "mean", "maximum", "consensus")
THRESHOLDS = (0.05, 0.10, 0.20, 0.30, 0.50)

RALLIES = {
    "independent_001": {
        "start": 15,
        "end": 314,
        "raw": "a53041211f302241b42b92b37c27dee9714b16d32330fc77be02fe2ae800cefd",
        "original_manifest": "86a8a049011110fb80cc86d18d9d772b090aeb351aa4ac8fec33a5f373506c32",
        "full_manifest": "b8b39354687fb3c3676973748132ae12540b0bb86d8b7f91f7381a430d158aa5",
        "predictions": "313a27afcf339cb7e982ac3c96d784b456574dc87ff53403f6a1def74f7860fb",
        "candidates": "ffb1682e55630545fbf844e7b977c28fec80f8d957175ff0251a8ce3f98f298c",
    },
    "independent_002": {
        "start": 180,
        "end": 287,
        "raw": "7a32920956877cc23f951132971ec2b73e7ba78e3228c7b84cd93c00b75b6128",
        "original_manifest": "fa5d19cb4e0895b7a63569afe956f307ddaccca4ae65c79e8d9f6a834e2f37b0",
        "full_manifest": "7ec99a5b6d412412b09e1eeba844a9c4a396779e3ca1a3a9469ddb16516fd630",
        "predictions": "e2f98a1bd58c5f68d1080eb7a13e3ccdb041d939776f182894aeb6218f95ca36",
        "candidates": "95dfdba7739411678a420b332adf4829bea854cb219145554d483bbce094ba53",
    },
}

EXPECTED_GIT = {
    "staged": "c6f0c481d8cc58473ff18195642ebaeef8cfd172edfdeccc67c82dc6bc11ef2a",
    "unstaged": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
}

INPUT_HASHES = {}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, expected):
    actual = sha256(path)
    require(actual == expected, f"Hash mismatch: {path}")
    INPUT_HASHES[str(path)] = actual


def read_manifest(path, expected):
    verify(path, expected)
    return json.loads(path.read_text())


def git_snapshot():
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")

    return {
        name: hashlib.sha256(
            subprocess.check_output(args, env=env)
        ).hexdigest()
        for name, args in {
            "staged": ["git", "diff", "--cached", "--binary"],
            "unstaged": ["git", "diff", "--binary"],
        }.items()
    }


def validate_maps(maps, shape):
    require(maps.shape == shape, "Heatmap shape mismatch")
    require(maps.dtype == np.float32, "Heatmap dtype mismatch")
    require(np.isfinite(maps).all(), "Nonfinite heatmap")
    require(
        maps.min() >= 0 and maps.max() <= 1,
        "Probability outside [0, 1]",
    )


def combine(contexts, original_channel):
    original = contexts[original_channel]

    ordered = np.stack([
        contexts[channel] for channel in sorted(contexts)
    ])

    n = len(ordered)

    require(1 <= n <= 3, "Invalid context count")

    # For the two outermost frames, use the only available map.
    # The second and penultimate frames have middle context.
    if n == 1:
        return {method: original for method in METHODS}

    consensus = np.sort(ordered, axis=0)[-2]

    return {
        "original": original,
        "middle": contexts.get(1, original),
        "mean": np.mean(ordered, axis=0, dtype=np.float32),
        "maximum": np.max(ordered, axis=0),
        "consensus": consensus,
    }


def self_test():
    maps = {
        0: np.array([[0.2, 0.9]], dtype=np.float32),
        1: np.array([[0.8, 0.1]], dtype=np.float32),
        2: np.array([[0.6, 0.2]], dtype=np.float32),
    }

    result = combine(maps, 0)

    require(
        np.allclose(result["original"], [[0.2, 0.9]]),
        "Original strategy failed",
    )

    require(
        np.allclose(result["middle"], [[0.8, 0.1]]),
        "Middle strategy failed",
    )

    require(
        np.allclose(result["mean"], [[1.6/3, 1.2/3]]),
        "Mean strategy failed",
    )

    require(
        np.allclose(result["maximum"], [[0.8, 0.9]]),
        "Maximum strategy failed",
    )

    require(
        np.allclose(result["consensus"], [[0.6, 0.2]]),
        "Consensus strategy failed",
    )

    two = combine({0: maps[0], 1: maps[1]}, 0)

    require(
        np.allclose(two["consensus"], [[0.2, 0.1]]),
        "Two-context consensus failed",
    )

    for result in combine({2: maps[2]}, 2).values():
        require(
            np.array_equal(result, maps[2]),
            "Boundary fallback failed",
        )

    print("Synthetic combination tests: PASS")


def check_original_parity(predictions, candidates, directory, cfg):
    """Reproduce every original prediction and candidate."""

    pred_path = directory / "threshold_predictions.csv"
    cand_path = directory / "threshold_candidates.csv"

    verify(pred_path, cfg["predictions"])
    verify(cand_path, cfg["candidates"])

    old_pred = pd.read_csv(pred_path)
    old_cand = pd.read_csv(cand_path)

    pred_keys = ["threshold", "frame"]
    cand_keys = pred_keys + ["candidate_rank"]

    new_pred = predictions[
        predictions["method"].eq("original")
    ]

    new_cand = candidates[
        candidates["method"].eq("original")
    ]

    for old, new, keys, numeric, flag in [
        (
            old_pred, new_pred, pred_keys,
            ["x", "y", "score", "peak_probability", "candidate_count"],
            "detected",
        ),
        (
            old_cand, new_cand, cand_keys,
            [
                "x", "y", "heatmap_mass", "peak_probability",
                "component_pixels", "model_x", "model_y",
            ],
            "selected",
        ),
    ]:
        a = old.sort_values(keys).reset_index(drop=True)
        b = new.sort_values(keys).reset_index(drop=True)

        require(len(a) == len(b), "Original parity row mismatch")

        require(
            not a.duplicated(keys).any()
            and not b.duplicated(keys).any(),
            "Duplicate parity keys",
        )

        require(
            np.array_equal(a[keys].to_numpy(), b[keys].to_numpy()),
            "Original parity key mismatch",
        )

        require(
            np.allclose(
                a[numeric].to_numpy(dtype=float),
                b[numeric].to_numpy(dtype=float),
                atol=1e-6,
                rtol=0,
                equal_nan=True,
            ),
            "Original decoded numeric parity failed",
        )

        require(
            np.array_equal(
                a[flag].astype(str).str.lower(),
                b[flag].astype(str).str.lower(),
            ),
            "Original detection/selection parity failed",
        )

    print(
        f"Original decoder parity: PASS "
        f"({len(old_pred)} predictions, "
        f"{len(old_cand)} candidates)"
    )


def process_rally(rally, cfg, smoke_manifest):
    start, end = cfg["start"], cfg["end"]
    n = end - start + 1

    original_dir = ROOT / f"wasb_{rally}_round_001"
    full_dir = ROOT / f"wasb_overlapping_{rally}_round_001"

    original = read_manifest(
        original_dir / "capture_manifest.json",
        cfg["original_manifest"],
    )

    full = read_manifest(
        full_dir / "capture_manifest.json",
        cfg["full_manifest"],
    )

    require(full["rally"] == rally, "Rally mismatch")

    require(
        original["ground_truth_access"] is False
        and full["ground_truth_access"] is False
        and full["annotation_access"] is False,
        "Unexpected capture provenance",
    )

    require(
        original["raw_heatmap_sha256"] == cfg["raw"],
        "Original raw provenance mismatch",
    )

    require(
        full["start_frame"] == start
        and full["end_frame"] == end,
        "Capture interval mismatch",
    )

    old_starts = set(range(start, end - 1, 3))
    all_starts = set(range(start, end - 1))

    expected_original_windows = [
        list(range(i, i + 3)) for i in sorted(old_starts)
    ]

    require(
        [w["input_frames"] for w in original["windows"]]
        == expected_original_windows,
        "Original window mapping mismatch",
    )

    require(
        [w["retained_frames"] for w in original["windows"]]
        == expected_original_windows,
        "Original retained frame mapping mismatch",
    )

    records = {}

    for directory, windows in [
        (
            SMOKE,
            [
                r for r in smoke_manifest["windows"]
                if r["rally"] == rally
                and r["purpose"] == "additional_temporal_context"
            ],
        ),
        (full_dir, full["windows"]),
    ]:
        for record in windows:
            first = record["input_frames"][0]

            require(
                record["rally"] == rally,
                "Window belongs to another rally",
            )

            require(
                first not in records and first not in old_starts,
                "Duplicate temporal window",
            )

            require(
                record["input_frames"] == list(range(first, first+3)),
                "Window frame mapping mismatch",
            )

            records[first] = (
                directory / record["file"],
                record["sha256"],
            )

    require(
        old_starts | set(records) == all_starts,
        "Incomplete temporal window inventory",
    )

    raw_path = original_dir / "raw_heatmaps.npz"

    verify(raw_path, cfg["raw"])

    with np.load(raw_path, allow_pickle=False) as cache:
        indices = cache["frame_indices"]
        original_maps = cache["probabilities"]
        affines = cache["inverse_affines"]

    require(
        np.array_equal(indices, np.arange(start, end+1)),
        "Original index mismatch",
    )

    validate_maps(original_maps, (n, 288, 512))

    require(
        affines.shape == (n, 2, 3)
        and np.isfinite(affines).all(),
        "Invalid original affines",
    )

    width = original["video"]["width"]
    height = original["video"]["height"]

    require(
        (width, height) == (1728, 1080),
        "Unexpected video dimensions",
    )

    loaded = set()

    @lru_cache(maxsize=3)
    def get_window(first):
        require(first in all_starts, "Unexpected window start")

        if first in old_starts:
            return original_maps[first-start:first-start+3]

        path, digest = records[first]

        verify(path, digest)

        with np.load(path, allow_pickle=False) as cache:
            frames = cache["input_frames"]
            maps = cache["probabilities"]
            inverse = cache["inverse_affine"]

        require(
            frames.tolist() == list(range(first, first+3)),
            "Cached window index mismatch",
        )

        validate_maps(maps, (3, 288, 512))

        require(
            inverse.shape == (2, 3)
            and np.isfinite(inverse).all(),
            "Invalid cached affine",
        )

        for frame in frames:
            require(
                np.allclose(
                    inverse, affines[frame-start],
                    atol=1e-12, rtol=0,
                ),
                "Temporal context affine mismatch",
            )

        loaded.add(first)

        return maps

    prediction_rows = []
    candidate_rows = []
    context_rows = []

    for i, frame in enumerate(range(start, end+1)):
        contexts = {}

        for first in range(
            max(start, frame-2),
            min(frame, end-2)+1,
        ):
            channel = frame-first
            contexts[channel] = get_window(first)[channel]

        original_channel = (frame-start) % 3

        require(
            original_channel in contexts,
            "Original temporal context missing",
        )

        require(
            np.array_equal(
                contexts[original_channel],
                original_maps[i],
            ),
            "Original heatmap mapping mismatch",
        )

        context_count = len(contexts)

        context_rows.append({
            "rally": rally,
            "frame": frame,
            "context_count": context_count,
            "original_channel": original_channel,
            "channel_0_available": 0 in contexts,
            "channel_1_available": 1 in contexts,
            "channel_2_available": 2 in contexts,
        })

        combined = combine(contexts, original_channel)

        for method, heatmap in combined.items():
            validate_maps(heatmap, (288, 512))

            for threshold in THRESHOLDS:
                candidates = decode_heatmap(
                    heatmap,
                    affines[i],
                    width,
                    height,
                    threshold,
                )

                key = {
                    "rally": rally,
                    "frame": frame,
                    "method": method,
                    "threshold": threshold,
                }

                chosen = candidates[0] if candidates else None

                prediction_rows.append({
                    **key,
                    "context_count": context_count,
                    "detected": chosen is not None,
                    "x": chosen["x"] if chosen else np.nan,
                    "y": chosen["y"] if chosen else np.nan,
                    "score": (
                        chosen["heatmap_mass"] if chosen else np.nan
                    ),
                    "peak_probability": (
                        chosen["peak_probability"] if chosen else np.nan
                    ),
                    "candidate_count": len(candidates),
                })

                for rank, candidate in enumerate(candidates, 1):
                    candidate_rows.append({
                        **key,
                        "candidate_rank": rank,
                        "selected": rank == 1,
                        **{
                            name: candidate[name]
                            for name in [
                                "x", "y", "heatmap_mass",
                                "peak_probability", "component_pixels",
                                "model_x", "model_y",
                            ]
                        },
                    })

        if (i+1) % 50 == 0 or i+1 == n:
            print(
                f"{rally}: {i+1}/{n} frames decoded",
                flush=True,
            )

    require(
        loaded == set(records),
        "Not all additional windows consumed",
    )

    predictions = pd.DataFrame(prediction_rows)
    candidates = pd.DataFrame(candidate_rows)
    inventory = pd.DataFrame(context_rows)

    require(
        len(predictions) == n * len(METHODS) * len(THRESHOLDS),
        "Prediction row count mismatch",
    )

    require(
        inventory["context_count"].value_counts().to_dict()
        == {1: 2, 2: 2, 3: n-4},
        "Context distribution mismatch",
    )

    check_original_parity(
        predictions, candidates, original_dir, cfg
    )

    get_window.cache_clear()

    return predictions, candidates, inventory


def main():
    require(
        not OUT.exists() and not OUT.is_symlink(),
        "Output directory already exists",
    )

    git_before = git_snapshot()

    require(git_before == EXPECTED_GIT, "Git diffs changed")

    script_hash = sha256(__file__)

    print("Frozen script SHA-256:", script_hash)

    for name, digest in {
        "adapter_v2.py":
            "2d5a2b89e8787eee02e25533c4d65ce13f19d52c3b712deb2eaac230fa9ac85e",
        "run_wasb_overlapping_v1.py":
            "c8c8daa707acf9115699b428d1be6ecb2017c3405e59a6a4e3514b84c3f6f2ed",
        "run_wasb_overlapping_full_v1.py":
            "80d28944e512d747a240b31e1075b6024fd1190038b560e864fcbecbefbc5adf",
    }.items():
        verify(Path(__file__).parent / name, digest)

    verify(
        Path("configs/tracking_v1_frozen.json"),
        "e170666084d1d6823427b2a4918edd8a032e707cca08e73a1fe7c248371e3fa2",
    )

    smoke_manifest = read_manifest(
        SMOKE / "capture_manifest.json",
        "080af84ff223dd355d22bac688edc106ebd948755fa3e1935fa513d927c44147",
    )

    require(
        smoke_manifest["annotation_access"] is False
        and smoke_manifest["ground_truth_access"] is False,
        "Unexpected smoke provenance",
    )

    require(
        smoke_manifest["environment"]["opencv"] == cv2.__version__
        and smoke_manifest["environment"]["numpy"] == np.__version__,
        "Decoder environment changed",
    )

    cv2.setNumThreads(1)

    self_test()

    begin = time.perf_counter()

    pred_tables = []
    cand_tables = []
    inventories = []

    for rally, cfg in RALLIES.items():
        print(f"\n=== COMBINE {rally} ===")

        pred, cand, inventory = process_rally(
            rally, cfg, smoke_manifest
        )

        pred_tables.append(pred)
        cand_tables.append(cand)
        inventories.append(inventory)

    predictions = pd.concat(pred_tables, ignore_index=True)
    candidates = pd.concat(cand_tables, ignore_index=True)
    inventory = pd.concat(inventories, ignore_index=True)

    keys = ["rally", "frame", "method", "threshold"]

    require(len(predictions) == 10200, "Prediction total mismatch")

    require(len(inventory) == 408, "Frame inventory mismatch")

    require(
        inventory["context_count"].sum() == 1212,
        "Context-map total mismatch",
    )

    require(
        candidates["method"].eq("original").sum() == 3923,
        "Original candidate total mismatch",
    )

    require(
        not predictions.duplicated(keys).any(),
        "Duplicate prediction keys",
    )

    require(
        not candidates.duplicated(keys + ["candidate_rank"]).any(),
        "Duplicate candidate keys",
    )

    counts = (
        candidates.groupby(keys)
        .size()
        .rename("actual_count")
        .reset_index()
    )

    checked = predictions.merge(
        counts, on=keys, how="left", validate="one_to_one"
    )

    require(
        checked["actual_count"].fillna(0)
        .eq(checked["candidate_count"]).all(),
        "Candidate count mismatch",
    )

    require(
        np.array_equal(
            predictions["detected"].to_numpy(),
            predictions["candidate_count"].gt(0).to_numpy(),
        ),
        "Detection flags mismatch",
    )

    summary = (
        predictions.groupby(["method", "threshold"])
        .agg(
            frames=("frame", "size"),
            observations=("detected", "sum"),
            candidate_records=("candidate_count", "sum"),
        )
        .reset_index()
    )

    summary["coverage_pct"] = (
        100 * summary["observations"] / summary["frames"]
    )

    require(len(summary) == 25, "Configuration count mismatch")

    require(
        summary["frames"].eq(408).all(),
        "Incomplete configuration",
    )

    control = summary[
        summary["method"].eq("original")
        & summary["threshold"].eq(0.30)
    ]

    require(
        control["observations"].iloc[0] == 325,
        "Original baseline coverage mismatch",
    )

    require(git_snapshot() == git_before, "Git diffs changed")
    require(sha256(__file__) == script_hash, "Script changed")

    for path, expected in INPUT_HASHES.items():
        require(
            sha256(path) == expected,
            f"Source changed: {path}",
        )

    OUT.mkdir(parents=False, exist_ok=False)

    tables = {
        "combined_predictions.csv": predictions,
        "combined_candidates.csv": candidates,
        "context_inventory.csv": inventory,
        "combination_summary.csv": summary,
    }

    for name, table in tables.items():
        with (OUT / name).open("x") as f:
            table.to_csv(f, index=False)

    manifest = {
        "phase": "13.7E.5",
        "experiment": OUT.name,
        "diagnostic_footage": True,
        "annotation_access": False,
        "ground_truth_access": False,
        "neural_inference_executed": False,
        "accuracy_evaluated": False,
        "production_promotion": False,
        "methods": list(METHODS),
        "thresholds": list(THRESHOLDS),
        "threshold_operator": ">",
        "selection": "maximum heatmap mass",
        "consensus": "second-highest pixel probability",
        "single_context_policy": "use only available heatmap",
        "middle_missing_policy": "use original heatmap",
        "interpolation": False,
        "original_decoder_parity_passed": True,
        "frames": 408,
        "context_maps": 1212,
        "configurations": 25,
        "processing_seconds": time.perf_counter() - begin,
        "script_sha256": script_hash,
        "source_fingerprints": INPUT_HASHES,
        "git_diff_fingerprints_before": git_before,
        "git_diff_fingerprints_after": git_snapshot(),
        "outputs": {
            name: sha256(OUT / name) for name in tables
        },
    }

    with (OUT / "combination_manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2, allow_nan=False)

    with (OUT / "fingerprints.sha256").open("x") as f:
        for path in sorted(OUT.iterdir()):
            if path.name != "fingerprints.sha256":
                f.write(f"{sha256(path)}  {path.name}\n")

    print("\n=== COMBINATION COVERAGE SUMMARY ===")
    print(summary.round(3).to_string(index=False))

    print("\n=== OUTPUTS ===")
    for name, table in tables.items():
        print(f"{name}: {len(table):,} rows")

    print("\nOriginal decoder parity: PASS")
    print("Context inventory: PASS")
    print("No annotations accessed.")
    print("No neural inference performed.")
    print("Accuracy not yet evaluated.")
    print("Git diff fingerprints unchanged.")
    print("Output:", OUT)

    print(
        "Manifest SHA-256:",
        sha256(OUT / "combination_manifest.json"),
    )

    print("\n=== PHASE 13.7E.5 COMPLETE ===")


if __name__ == "__main__":
    main()
