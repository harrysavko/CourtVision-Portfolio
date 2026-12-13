"""Phase 13.7E.4: capture remaining overlapping WASB windows.

Annotation-free inference using verified existing model interfaces.
Never overwrite previous captures or repeat completed windows.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from . import run_wasb_overlapping_v1 as smoke


DATA = smoke.DATA
SMOKE = smoke.SMOKE_OUT

SMOKE_SCRIPT_HASH = (
    "c8c8daa707acf9115699b428d1be6ecb2017c3405e59a6a4e3514b84c3f6f2ed"
)

SMOKE_MANIFEST_HASH = (
    "080af84ff223dd355d22bac688edc106ebd948755fa3e1935fa513d927c44147"
)

EXPECTED_NEW_WINDOWS = {
    "independent_001": 196,
    "independent_002": 68,
}

EXPECTED_GIT = {
    "staged":
        "c6f0c481d8cc58473ff18195642ebaeef8cfd172edfdeccc67c82dc6bc11ef2a",
    "unstaged":
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
}

require = smoke.require
sha256 = smoke.sha256_file


def verify_smoke():
    manifest_path = SMOKE / "capture_manifest.json"

    require(
        sha256(manifest_path) == SMOKE_MANIFEST_HASH,
        "Smoke manifest fingerprint mismatch",
    )

    require(
        sha256(smoke.__file__) == SMOKE_SCRIPT_HASH,
        "Smoke runner fingerprint mismatch",
    )

    manifest = json.loads(manifest_path.read_text())

    require(
        manifest["script_sha256"] == SMOKE_SCRIPT_HASH,
        "Smoke script provenance mismatch",
    )

    require(
        manifest["ground_truth_access"] is False
        and manifest["annotation_access"] is False
        and manifest["accuracy_evaluated"] is False,
        "Unexpected smoke-test provenance",
    )

    require(
        manifest["forward_passes"] == 6
        and manifest["parity_windows"] == 2
        and manifest["additional_windows"] == 4,
        "Smoke pass count mismatch",
    )

    require(
        manifest["environment"] == smoke.environment(),
        "Environment differs from smoke test",
    )

    for path, digest in manifest["source_fingerprints"].items():
        require(
            sha256(Path(path)) == digest,
            f"Smoke source changed: {path}",
        )

    sources = {
        str(manifest_path): SMOKE_MANIFEST_HASH,
        str(Path(smoke.__file__).resolve()): SMOKE_SCRIPT_HASH,
    }

    reused = {}

    for rally, config in smoke.RALLIES.items():
        records = [
            r for r in manifest["windows"]
            if r["rally"] == rally
        ]

        start = config["start"]

        require(
            [r["input_frames"][0] for r in records]
            == [start, start + 1, start + 2],
            f"{rally}: unexpected smoke windows",
        )

        require(
            records[0]["parity"]["logits_exact"]
            and records[0]["parity"]["probabilities_exact"]
            and records[0]["parity"]["parity_passed"],
            f"{rally}: exact original parity not established",
        )

        reused[rally] = []

        for record in records:
            path = SMOKE / record["file"]

            require(
                sha256(path) == record["sha256"],
                f"Smoke window changed: {path}",
            )

            with np.load(path, allow_pickle=False) as cache:
                require(
                    cache["input_frames"].tolist()
                    == record["input_frames"],
                    "Smoke frame indices mismatch",
                )

                require(
                    cache["probabilities"].shape
                    == (3, 288, 512),
                    "Smoke probability shape mismatch",
                )

            sources[str(path)] = record["sha256"]

            if record["purpose"] == "additional_temporal_context":
                reused[rally].append(record)

        require(
            len(reused[rally]) == 2,
            f"{rally}: reusable window count mismatch",
        )

    print("All six smoke captures verified.")

    return reused, sources


def main(rally):
    config = smoke.RALLIES[rally]

    output = DATA / f"wasb_overlapping_{rally}_round_001"

    require(
        not output.exists() and not output.is_symlink(),
        f"Output already exists: {output}",
    )

    git_before = smoke.git_snapshot()

    require(
        git_before == EXPECTED_GIT,
        "Existing Git diff fingerprints changed",
    )

    script_hash = sha256(__file__)

    require(
        shutil.disk_usage(DATA).free >= 2 * 1024**3,
        "Less than 2 GiB free storage",
    )

    smoke.self_test()
    smoke.configure_runtime()

    reused, source_hashes = verify_smoke()

    original_manifest, raw_path, original_hashes = (
        smoke.verify_rally(rally)
    )

    source_hashes.update(original_hashes)
    source_hashes[str(Path(__file__).resolve())] = script_hash

    start, end = config["start"], config["end"]

    complete, existing, additional = smoke.plan_contexts(
        start, end
    )

    smoke_starts = {
        r["input_frames"][0] for r in reused[rally]
    }

    require(
        smoke_starts.issubset(additional),
        "Smoke additions overlap original windows",
    )

    remaining = sorted(set(additional) - smoke_starts)

    require(
        len(remaining) == EXPECTED_NEW_WINDOWS[rally],
        "Remaining-window count mismatch",
    )

    require(
        set(existing) | smoke_starts | set(remaining)
        == set(complete),
        "Incomplete context inventory",
    )

    require(
        len(existing) + len(smoke_starts) + len(remaining)
        == len(complete),
        "Duplicate context inventory",
    )

    with np.load(raw_path, allow_pickle=False) as cache:
        original_affines = cache["inverse_affines"]

    print("\n=== FROZEN WINDOW PLAN ===")
    print("Rally:", rally)
    print("Original windows:", len(existing))
    print("Reused smoke windows:", len(smoke_starts))
    print("New forward passes:", len(remaining))
    print("Total unique windows:", len(complete))

    # Check reusable smoke geometry against the original cache.
    for record in reused[rally]:
        with np.load(
            SMOKE / record["file"],
            allow_pickle=False,
        ) as cache:
            inverse = cache["inverse_affine"]

            for frame in record["input_frames"]:
                require(
                    np.allclose(
                        inverse,
                        original_affines[frame - start],
                        atol=1e-12,
                        rtol=0,
                    ),
                    "Smoke affine mismatch",
                )

    model = smoke.load_wasb(
        smoke.CHECKPOINT,
        smoke.CHECKPOINT_HASH,
    )

    require(
        sum(p.numel() for p in model.parameters()) == 1481427,
        "Unexpected parameter count",
    )

    require(
        not model.training
        and all(
            p.device.type == "cpu"
            for p in model.parameters()
        ),
        "Unexpected model mode or device",
    )

    cap = cv2.VideoCapture(str(config["video"]))
    records = []

    wall_start = time.perf_counter()

    try:
        width, height = smoke.check_video(
            cap, original_manifest
        )

        output.mkdir(parents=False, exist_ok=False)

        windows = smoke.make_windows(remaining)

        for window, frames, decode_seconds in smoke.decode_windows(
            cap, windows, width, height
        ):
            indices = window["input_frames"]

            require(
                indices[0] == remaining[len(records)],
                "Unexpected window order",
            )

            begin = time.perf_counter()

            raw, maps, inverse = smoke.infer_window(
                model, frames
            )

            elapsed = time.perf_counter() - begin

            for frame in indices:
                require(
                    np.allclose(
                        inverse,
                        original_affines[frame - start],
                        atol=1e-12,
                        rtol=0,
                    ),
                    "New window affine mismatch",
                )

            name, digest = smoke.save_window(
                output,
                rally,
                indices,
                raw,
                maps,
                inverse,
            )

            record = {
                "rally": rally,
                "input_frames": indices,
                "file": name,
                "sha256": digest,
                "decode_seconds": decode_seconds,
                "inference_seconds": elapsed,
                "channel_peak_probabilities": [
                    float(m.max()) for m in maps
                ],
            }

            # Preserve a capture record immediately after each window.
            with (output / "capture_journal.jsonl").open("a") as f:
                f.write(json.dumps(record, allow_nan=False) + "\n")

            records.append(record)

            done = len(records)

            if done == 1 or done % 10 == 0 or done == len(remaining):
                print(
                    f"{rally}: {done}/{len(remaining)} "
                    f"| frames {indices} "
                    f"| inference {elapsed:.3f}s",
                    flush=True,
                )

    finally:
        cap.release()

    wall_seconds = time.perf_counter() - wall_start

    require(
        len(records) == len(remaining),
        "Incomplete window capture",
    )

    require(
        [r["input_frames"][0] for r in records] == remaining,
        "Captured window inventory mismatch",
    )

    for record in records:
        require(
            sha256(output / record["file"]) == record["sha256"],
            "Captured file changed",
        )

    for path, digest in source_hashes.items():
        require(
            sha256(Path(path)) == digest,
            f"Source changed during capture: {path}",
        )

    require(
        smoke.git_snapshot() == git_before,
        "Git diff fingerprints changed",
    )

    manifest = {
        "phase": "13.7E.4",
        "experiment": output.name,
        "rally": rally,
        "model": "WASB tennis HRNet",
        "model_parameters": 1481427,
        "upstream_commit": smoke.UPSTREAM_COMMIT,
        "checkpoint_usage": "local academic evaluation only",
        "ground_truth_access": False,
        "annotation_access": False,
        "accuracy_evaluated": False,
        "production_promotion": False,
        "environment": smoke.environment(),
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
        "start_frame": start,
        "end_frame": end,
        "original_window_starts": existing,
        "reused_smoke_window_starts": sorted(smoke_starts),
        "new_window_starts": remaining,
        "total_unique_windows": len(complete),
        "forward_passes": len(records),
        "new_context_maps": len(records) * 3,
        "inference_seconds": sum(
            r["inference_seconds"] for r in records
        ),
        "decode_seconds": sum(
            r["decode_seconds"] for r in records
        ),
        "capture_wall_seconds": wall_seconds,
        "reused_smoke_windows": reused[rally],
        "windows": records,
        "source_fingerprints": source_hashes,
        "script_sha256": script_hash,
        "git_diff_fingerprints_before": git_before,
        "git_diff_fingerprints_after": smoke.git_snapshot(),
    }

    smoke.write_json(
        output / "capture_manifest.json",
        manifest,
    )

    smoke.write_fingerprints(
        output,
        "fingerprints.sha256",
        [
            *[r["file"] for r in records],
            "capture_journal.jsonl",
            "capture_manifest.json",
        ],
    )

    print("\n=== FULL CAPTURE SUMMARY ===")

    for key in [
        "rally",
        "total_unique_windows",
        "forward_passes",
        "new_context_maps",
        "inference_seconds",
        "decode_seconds",
        "capture_wall_seconds",
    ]:
        print(f"{key}: {manifest[key]}")

    print("Manifest SHA-256:", sha256(
        output / "capture_manifest.json"
    ))

    print("No annotations accessed.")
    print("No previous captures overwritten.")
    print("All source fingerprints preserved.")
    print("Git diff fingerprints unchanged.")
    print("Output:", output)
    print("\n=== FULL OVERLAPPING CAPTURE COMPLETE ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--rally",
        required=True,
        choices=list(smoke.RALLIES),
    )

    args = parser.parse_args()
    main(args.rally)
