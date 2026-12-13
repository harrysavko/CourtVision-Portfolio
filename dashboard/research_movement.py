"""Read existing, checksum-linked movement summaries without running inference."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path


class MovementError(ValueError):
    pass


def _read(path):
    try:
        result = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise MovementError(f"Cannot read {path.name}: {exc}") from exc
    if not isinstance(result, dict):
        raise MovementError(f"Invalid object in {path.name}")
    return result


def _count(value):
    if type(value) is not int or value < 0:
        raise MovementError("Invalid frame count")
    return value


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise MovementError("Invalid movement metric")
    return float(value)


def _safe(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise MovementError("Asset escapes the research directory")
    return path


def load_summary(clip, root=None):
    """Return the selected clip's batch summary after checking its movement file.

    The batch manifest is an existing local research artifact, not an independent
    accuracy assessment. No fallback to another clip is allowed.
    """
    if clip.kind != "research" or not clip.movement:
        return None
    root = Path(root or os.environ.get("COURTVISION_RESEARCH_ROOT", Path.home() / "Downloads")).resolve()
    path = _safe(root, clip.movement)
    if path.name != "movement.json" or not path.is_file():
        raise MovementError("Registered movement file is unavailable")
    manifest_path = _safe(root, path.parent.parent / "batch_manifest.json")
    batch = _read(manifest_path)
    if batch.get("schema") != "courtvision_multi_movement_batch_v1":
        raise MovementError("Unsupported movement batch schema")
    entries = batch.get("clips")
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise MovementError("Invalid movement clip inventory")
    matches = [e for e in entries if e.get("clip_id") == clip.id]
    if len(matches) != 1:
        raise MovementError("Selected clip must occur exactly once in the batch")
    entry = matches[0]
    if entry.get("folder") != path.parent.name:
        raise MovementError("Movement folder does not match the selected clip")
    try:
        expected = entry["output_sha256"]["movement.json"]
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise MovementError("Movement file checksum mismatch")
        frames = _count(entry["active_frames"])
        if not frames:
            raise MovementError("No active frames")
        summary = entry["summary"]
        players = {}
        for side in ("near", "far"):
            p = summary[side]
            counts = {k: _count(v) for k, v in p["position_status_counts"].items()}
            samples = _count(p["position_samples"])
            coverage = _number(p["coverage"])
            assigned = _count(p["assigned"])
            intervals = _count(p["supported_intervals"])
            if (p["active_frames"] != frames or sum(counts.values()) != frames
                    or not 0 <= samples <= assigned <= frames or not 0 <= coverage <= 1
                    or not math.isclose(coverage, samples / frames, abs_tol=1e-6)
                    or intervals > max(0, samples - 1)):
                raise MovementError(f"Inconsistent {side} player summary")
            players[side] = dict(samples=samples, coverage=coverage, assigned=assigned,
                                 intervals=intervals, statuses=counts,
                                 seconds=_number(p["supported_seconds"]),
                                 distance=_number(p["observed_smoothed_path_m"]))
        b = summary["ball"]
        raw = _count(b["raw_samples"])
        rays = _count(b["ray_samples"])
        statuses = {k: _count(v) for k, v in b["ray_status_counts"].items()}
        if not 0 <= rays <= raw <= frames or sum(statuses.values()) != frames:
            raise MovementError("Inconsistent ball summary")
    except (KeyError, TypeError, AttributeError, OSError) as exc:
        raise MovementError("Incomplete or unreadable movement summary") from exc
    return dict(frames=frames, players=players, ball=dict(raw=raw, rays=rays, statuses=statuses))
