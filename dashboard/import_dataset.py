"""Import a private ETL output folder into dashboard/local_data/.

The importer only reads from the source. It copies the five ETL output files
(and optionally the court calibration), checks them, and writes a
``dataset.json`` manifest that records where each file came from and its
SHA-256. The dashboard re-verifies those checksums every time it loads the
dataset.

It never copies video, model weights, cached heatmaps, annotations or any
other research artifact. ``dashboard/local_data/`` is gitignored.

Example (run from the repository root):

    python dashboard/import_dataset.py \\
        --source ../courtvision/output/original \\
        --calibration ../courtvision/data/court_calibration.json \\
        --metadata ../courtvision/data/sample_tracking.json \\
        --etl-transform ../courtvision/src/transform.py \\
        --id original --label "Real broadcast rally"
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import data_layer as dl

METADATA_KEYS = ("match_id", "fps", "width", "height", "total_frames", "duration_seconds")


def _relative(path: Path) -> str:
    try:
        return os.path.relpath(path.resolve(), dl.REPO_ROOT)
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, type=Path, help="Folder holding the five ETL output files.")
    parser.add_argument("--id", required=True, help="Dataset id; also the folder name under local_data/.")
    parser.add_argument("--label", required=True, help="Name shown in the dashboard's dataset selector.")
    parser.add_argument("--kind", default="real", choices=["real", "custom"], help="Dataset kind.")
    parser.add_argument("--calibration", type=Path, help="court_calibration.json used by the ETL run.")
    parser.add_argument("--metadata", type=Path,
                        help="ETL input JSON; only its frame size, FPS, frame count and match id are read.")
    parser.add_argument("--etl-transform", type=Path,
                        help="The transform.py that produced the outputs; its SHA-256 is recorded.")
    parser.add_argument("--video-sha256", help="SHA-256 of the source video, if known (the video is not copied).")
    parser.add_argument("--description", default="", help="One-paragraph description shown in the dashboard.")
    parser.add_argument("--note", action="append", default=[], help="Provenance or limitation note (repeatable).")
    parser.add_argument("--force", action="store_true", help="Replace an existing local dataset with the same id.")
    args = parser.parse_args(argv)

    source = args.source
    missing = [name for name in dl.ETL_FILES if not (source / name).is_file()]
    if missing:
        print(f"error: {source} is missing {', '.join(missing)}", file=sys.stderr)
        return 1

    target = dl.local_data_dir() / args.id
    if target.exists() and not args.force:
        print(f"error: {target} already exists (use --force to replace it)", file=sys.stderr)
        return 1

    metadata = {}
    if args.metadata:
        raw = dl.read_json(args.metadata)
        if raw is None:
            print(f"error: could not read {args.metadata}", file=sys.stderr)
            return 1
        metadata = {k: raw[k] for k in METADATA_KEYS if k in raw}

    etl = {"parameters": dl.ETL_PARAMETERS}
    if args.etl_transform:
        etl["transform_sha256"] = dl.sha256_file(args.etl_transform)
        etl["transform_source"] = _relative(args.etl_transform)
        repo_sha = dl.repository_etl_sha256()
        etl["matches_repository"] = bool(repo_sha and repo_sha == etl["transform_sha256"])

    # Validate the source in place before anything is copied.
    staged = dl.DatasetSpec(
        id=args.id, label=args.label, kind=args.kind, data_dir=source,
        calibration_path=args.calibration,
        manifest={"match_id": metadata.get("match_id"), "etl": etl,
                  "video": {k: metadata[k] for k in ("width", "height", "total_frames") if k in metadata}},
    )
    preview = dl.load_dataset(staged)
    failed = [c for c in preview.checks if not c.passed and c.name != "ETL version"]
    for check in preview.checks:
        print(f"  [{'ok' if check.passed else 'FAIL'}] {check.name}: {check.detail}")
    if preview.problems and failed:
        print("error: source failed validation; nothing was copied", file=sys.stderr)
        return 1

    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)

    files = {}
    for name in dl.ETL_FILES:
        src = source / name
        dst = target / name
        shutil.copy2(src, dst)
        digest = dl.sha256_file(dst)
        if digest != dl.sha256_file(src):
            print(f"error: copy of {name} does not match its source", file=sys.stderr)
            return 1
        files[name] = {"sha256": digest, "bytes": dst.stat().st_size, "source": _relative(src)}

    calibration = None
    if args.calibration:
        dst = target / dl.CALIBRATION_FILE
        shutil.copy2(args.calibration, dst)
        calibration = {"file": dl.CALIBRATION_FILE, "sha256": dl.sha256_file(dst), "source": _relative(args.calibration)}

    video = {k: metadata[k] for k in ("width", "height", "fps", "total_frames", "duration_seconds") if k in metadata}
    if args.video_sha256:
        video["sha256"] = args.video_sha256

    manifest = {
        "schema_version": 1,
        "id": args.id,
        "label": args.label,
        "kind": args.kind,
        "description": args.description,
        "privacy": "Private, local only. Do not commit or redistribute.",
        "match_id": metadata.get("match_id") or preview.quality.get("match_id"),
        "video": video,
        "coordinate_systems": {
            "image": "original video pixels; origin top-left, y increases downwards",
            "court": "meters; x across the doubles width (0 to 10.97), y baseline to baseline (0 to 23.77)",
        },
        "etl": etl,
        "files": files,
        "calibration": calibration,
        "provenance": {
            "imported_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "importer": "dashboard/import_dataset.py",
            "metadata_source": _relative(args.metadata) if args.metadata else None,
            "copied": [*dl.ETL_FILES, *([dl.CALIBRATION_FILE] if calibration else [])],
            "not_copied": "video, model weights, cached heatmaps, annotations, research code",
        },
        "notes": args.note,
    }
    (target / dl.MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Imported {args.id!r} into {_relative(target)} ({len(files)} files).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
