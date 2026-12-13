"""Data layer for the CourtVision dashboard.

Discovers the datasets the dashboard can show, loads one into memory, and
checks it before use. Nothing here imports Streamlit, so the logic can be
tested with plain pytest and reused by ``import_dataset.py``.

Datasets
--------
* ``synthetic``: the public reference outputs in ``public_expected_output/``.
  It is always available, which keeps the public deployment working.
* Local datasets: one folder per dataset under ``dashboard/local_data/``
  (gitignored), each with a ``dataset.json`` manifest written by
  ``import_dataset.py``. These hold private real-world data and never leave
  the machine they were imported on.
* ``custom``: an optional folder named by the ``COURTVISION_DATA_DIR``
  environment variable.

All dataset files are read-only to the dashboard.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Locations
# ---------------------------------------------------------------------------

DASHBOARD_DIR = Path(__file__).resolve().parent
REPO_ROOT = DASHBOARD_DIR.parent
SYNTHETIC_DATA_DIR = REPO_ROOT / "public_expected_output"
SYNTHETIC_INPUT_DIR = REPO_ROOT / "public_sample"
ETL_TRANSFORM_PATH = REPO_ROOT / "src" / "transform.py"
MANIFEST_NAME = "dataset.json"


def local_data_dir() -> Path:
    """Root folder for private local datasets (overridable for tests)."""
    return Path(os.environ.get("COURTVISION_LOCAL_DATA_DIR", DASHBOARD_DIR / "local_data"))


# ---------------------------------------------------------------------------
# ETL output schema
# ---------------------------------------------------------------------------

CSV_FILES = ("ball_tracking.csv", "player_tracking.csv", "shot_statistics.csv", "player_summary.csv")
QUALITY_FILE = "data_quality.json"
ETL_FILES = (*CSV_FILES, QUALITY_FILE)
CALIBRATION_FILE = "court_calibration.json"

EXPECTED_COLUMNS = {
    "ball_tracking.csv": [
        "match_id", "frame", "timestamp", "ball_x", "ball_y",
        "detected", "outlier", "interpolated", "usable",
    ],
    "player_tracking.csv": [
        "match_id", "frame", "timestamp", "player_id", "pixel_x", "pixel_y",
        "court_x_m", "court_y_m", "detected", "raw_court_x_m", "raw_court_y_m",
        "distance_m", "speed_kmh",
    ],
    "shot_statistics.csv": [
        "match_id", "shot_id", "start_frame", "end_frame", "timestamp",
        "player_id", "duration_seconds", "projected_distance_m",
        "estimated_speed_kmh", "tracking_coverage", "speed_available",
    ],
    "player_summary.csv": [
        "match_id", "player_id", "total_frames", "detected_frames",
        "distance_m", "average_speed_kmh", "max_speed_kmh",
        "detection_rate_pct", "assigned_shots",
    ],
}

BOOL_COLUMNS = ["detected", "outlier", "interpolated", "usable", "speed_available"]
NUMERIC_COLUMNS = [
    "frame", "timestamp", "ball_x", "ball_y", "player_id", "pixel_x", "pixel_y",
    "court_x_m", "court_y_m", "raw_court_x_m", "raw_court_y_m", "distance_m",
    "speed_kmh", "shot_id", "start_frame", "end_frame", "duration_seconds",
    "projected_distance_m", "estimated_speed_kmh", "tracking_coverage",
    "total_frames", "detected_frames", "average_speed_kmh", "max_speed_kmh",
    "detection_rate_pct", "assigned_shots",
]

# Parameters hard-coded in src/transform.py. They are recorded with each
# dataset together with the SHA-256 of the transform.py that produced it, so
# the dashboard only quotes them when the versions match.
ETL_PARAMETERS = {
    "outlier_max_jump_px": 150,
    "interpolation_max_gap_frames": 3,
    "shot_min_coverage": 0.70,
    "smoothing_window_frames": 7,
    "attribution_max_box_heights": 1.5,
}

# ---------------------------------------------------------------------------
# Ball position states
# ---------------------------------------------------------------------------

OBSERVED = "Observed"
INTERPOLATED = "Interpolated"
REJECTED_INTERPOLATED = "Rejected → interpolated"
REJECTED = "Rejected"
MISSING = "Missing"
STATUS_ORDER = [OBSERVED, INTERPOLATED, REJECTED_INTERPOLATED, REJECTED, MISSING]
POSITIONED_STATUSES = {OBSERVED, INTERPOLATED, REJECTED_INTERPOLATED}
STATUS_DESCRIPTIONS = {
    OBSERVED: "detector observation kept by the ETL",
    INTERPOLATED: "no detection; position estimated by linear interpolation",
    REJECTED_INTERPOLATED: "detection rejected as an outlier; position estimated by interpolation",
    REJECTED: "detection rejected as an outlier; no position",
    MISSING: "no detection and no estimate",
}


def ball_status(ball: pd.DataFrame) -> pd.Series:
    """Classify each frame by how its ball position was obtained."""
    detected = ball["detected"].astype(bool)
    outlier = ball["outlier"].astype(bool)
    interpolated = ball["interpolated"].astype(bool)
    usable = ball["usable"].astype(bool)
    status = np.select(
        [
            outlier & interpolated,
            outlier,
            detected & usable & ~interpolated,
            interpolated & usable,
        ],
        [REJECTED_INTERPOLATED, REJECTED, OBSERVED, INTERPOLATED],
        default=MISSING,
    )
    return pd.Series(status, index=ball.index, dtype=object)


def runs(mask: pd.Series, frames: pd.Series) -> list[tuple[int, int]]:
    """Contiguous runs of True in ``mask``, as (first_frame, last_frame) pairs."""
    out: list[tuple[int, int]] = []
    start: int | None = None
    prev = 0
    for flag, frame in zip(mask.tolist(), frames.tolist()):
        if flag and start is None:
            start = int(frame)
        if not flag and start is not None:
            out.append((start, prev))
            start = None
        prev = int(frame)
    if start is not None:
        out.append((start, prev))
    return out


# ---------------------------------------------------------------------------
# Dataset descriptions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DatasetSpec:
    """Where a dataset lives and what is known about it before loading."""

    id: str
    label: str
    kind: str  # "synthetic", "real" or "custom"
    data_dir: Path
    calibration_path: Path | None
    manifest: dict = field(default_factory=dict, hash=False, compare=False)
    manifest_path: Path | None = None

    @property
    def is_synthetic(self) -> bool:
        return self.kind == "synthetic"


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


@dataclass
class Dataset:
    """A loaded dataset. Missing pieces are ``None`` and reported in ``problems``."""

    spec: DatasetSpec
    ball: pd.DataFrame | None
    players: pd.DataFrame | None
    shots: pd.DataFrame | None
    summary: pd.DataFrame | None
    quality: dict
    calibration: dict | None
    image_size: tuple[int, int] | None
    etl_parameters: dict | None
    problems: list[str]
    checks: list[Check]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path | None) -> dict | None:
    if path is None or not path.is_file():
        return None
    try:
        with path.open() as fh:
            value = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def repository_etl_sha256() -> str | None:
    return sha256_file(ETL_TRANSFORM_PATH) if ETL_TRANSFORM_PATH.is_file() else None


def synthetic_spec() -> DatasetSpec:
    return DatasetSpec(
        id="synthetic",
        label="Synthetic demo",
        kind="synthetic",
        data_dir=SYNTHETIC_DATA_DIR,
        calibration_path=SYNTHETIC_INPUT_DIR / CALIBRATION_FILE,
        manifest={
            "description": (
                "Deterministic simulated rally generated by scripts/generate_sample.py and processed "
                "by the containerized ETL. Public; included in the repository."
            ),
            "privacy": "Public synthetic data.",
            "metadata_source": str(SYNTHETIC_INPUT_DIR / "sample_tracking.json"),
            "etl": {"transform_sha256": "repository", "parameters": ETL_PARAMETERS},
            "notes": [
                "Simulated trajectories; figures show ETL behavior, not real match results.",
                "Ground truth in public_sample/ground_truth.json is held back for evaluation "
                "and is not used by the dashboard.",
            ],
        },
    )


def local_specs() -> tuple[list[DatasetSpec], list[str]]:
    """Datasets found under the local data folder, plus any discovery problems."""
    root = local_data_dir()
    specs: list[DatasetSpec] = []
    problems: list[str] = []
    if not root.is_dir():
        return specs, problems
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        manifest_path = folder / MANIFEST_NAME
        if not manifest_path.is_file():
            continue
        manifest = read_json(manifest_path)
        if manifest is None:
            problems.append(f"`{folder.name}/{MANIFEST_NAME}` could not be read; dataset skipped.")
            continue
        calibration = folder / CALIBRATION_FILE
        specs.append(DatasetSpec(
            id=str(manifest.get("id") or folder.name),
            label=str(manifest.get("label") or folder.name),
            kind=str(manifest.get("kind") or "real"),
            data_dir=folder,
            calibration_path=calibration if calibration.is_file() else None,
            manifest=manifest,
            manifest_path=manifest_path,
        ))
    return specs, problems


def custom_spec() -> DatasetSpec | None:
    folder = os.environ.get("COURTVISION_DATA_DIR")
    if not folder:
        return None
    calibration = os.environ.get("COURTVISION_CALIBRATION")
    return DatasetSpec(
        id="custom",
        label="Custom folder",
        kind="custom",
        data_dir=Path(folder),
        calibration_path=Path(calibration) if calibration else None,
        manifest={"description": f"ETL output folder from COURTVISION_DATA_DIR ({folder})."},
    )


def discover_datasets() -> tuple[list[DatasetSpec], list[str]]:
    """All datasets the dashboard can offer. Synthetic always comes first."""
    specs = [synthetic_spec()]
    local, problems = local_specs()
    seen = {s.id for s in specs}
    for spec in local:
        if spec.id in seen:
            problems.append(f"Local dataset id `{spec.id}` is already in use; dataset skipped.")
            continue
        specs.append(spec)
        seen.add(spec.id)
    custom = custom_spec()
    if custom is not None:
        specs.append(custom)
    return specs, problems


def fingerprint(spec: DatasetSpec) -> str:
    """Changes whenever any dataset file changes, so caches refresh."""
    parts = []
    paths = [spec.data_dir / name for name in ETL_FILES] + [spec.calibration_path, spec.manifest_path]
    for path in paths:
        if path is None:
            continue
        try:
            stat = path.stat()
            parts.append(f"{path}:{stat.st_size}:{stat.st_mtime_ns}")
        except OSError:
            parts.append(f"{path}:missing")
    return "|".join(parts)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _to_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    mapping = {"true": True, "false": False, "1": True, "0": False, "1.0": True, "0.0": False}
    return series.astype(str).str.strip().str.lower().map(mapping).fillna(False).astype(bool)


def read_etl_csv(path: Path, name: str) -> tuple[pd.DataFrame | None, list[str]]:
    """Read one ETL CSV with typed columns. Returns (frame, missing_columns)."""
    if not path.is_file():
        return None, list(EXPECTED_COLUMNS.get(name, []))
    df = pd.read_csv(path)
    missing = [c for c in EXPECTED_COLUMNS.get(name, []) if c not in df.columns]
    for col in BOOL_COLUMNS:
        if col in df.columns:
            df[col] = _to_bool(df[col])
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df, missing


def _image_size(spec: DatasetSpec) -> tuple[int, int] | None:
    video = spec.manifest.get("video") or {}
    if video.get("width") and video.get("height"):
        return int(video["width"]), int(video["height"])
    source = spec.manifest.get("metadata_source")
    meta = read_json(Path(source)) if source else None
    if meta and meta.get("width") and meta.get("height"):
        return int(meta["width"]), int(meta["height"])
    return None


def _etl_parameters(spec: DatasetSpec, repo_sha: str | None) -> tuple[dict | None, Check]:
    """ETL thresholds to quote in the UI, only when the producing ETL version is known."""
    etl = spec.manifest.get("etl") or {}
    recorded = etl.get("transform_sha256")
    params = etl.get("parameters")
    if recorded == "repository":
        return params, Check("ETL version", True, "Produced by this repository's src/transform.py.")
    if recorded and repo_sha and recorded == repo_sha:
        return params, Check(
            "ETL version", True,
            f"Produced by an ETL whose transform.py matches this repository (SHA-256 {recorded[:12]}…).",
        )
    if recorded:
        return params, Check(
            "ETL version", False,
            f"Produced by a different transform.py (SHA-256 {recorded[:12]}…); thresholds are quoted from the manifest.",
        )
    return None, Check("ETL version", False, "Unknown; ETL thresholds are not quoted.")


def validate(dataset: Dataset) -> list[Check]:
    """Consistency checks between files, the quality report and the manifest."""
    checks: list[Check] = []
    ball, players, shots, summary, quality = (
        dataset.ball, dataset.players, dataset.shots, dataset.summary, dataset.quality,
    )
    manifest = dataset.spec.manifest

    # Match IDs agree across every file.
    ids = set()
    for df in (ball, players, shots, summary):
        if df is not None and "match_id" in df.columns:
            ids.update(str(v) for v in df["match_id"].dropna().unique())
    if quality.get("match_id"):
        ids.add(str(quality["match_id"]))
    if manifest.get("match_id"):
        ids.add(str(manifest["match_id"]))
    checks.append(Check("Match ID", len(ids) == 1, ", ".join(sorted(ids)) or "none found"))

    # Frame counts.
    total = quality.get("total_frames")
    expected_total = (manifest.get("video") or {}).get("total_frames", total)
    if ball is not None:
        frames = ball["frame"].dropna().astype(int)
        contiguous = (
            not frames.empty and frames.is_unique
            and frames.min() == 0 and frames.max() == len(frames) - 1
        )
        ok = (
            contiguous
            and (total is None or len(frames) == total)
            and (expected_total is None or len(frames) == expected_total)
        )
        checks.append(Check(
            "Frame count", bool(ok),
            f"{len(frames)} ball frames, quality report {total}, metadata {expected_total}"
            + ("" if contiguous else "; frames are not contiguous from 0"),
        ))
    if players is not None and total:
        n_players = players["player_id"].nunique()
        ok = len(players) == total * n_players == quality.get("player_records", len(players))
        checks.append(Check(
            "Player records", bool(ok),
            f"{len(players)} records for {n_players} players over {total} frames",
        ))

    # The quality report agrees with the CSVs it summarizes.
    pairs = []
    if ball is not None:
        pairs += [
            ("original_ball_detections", int(ball["detected"].sum())),
            ("ball_outliers_removed", int(ball["outlier"].sum())),
            ("interpolated_frames", int(ball["interpolated"].sum())),
            ("usable_ball_frames", int(ball["usable"].sum())),
            ("missing_ball_frames", int((~ball["usable"]).sum())),
        ]
    if shots is not None:
        pairs += [
            ("candidate_shots", len(shots)),
            ("assigned_shots", int(shots["player_id"].notna().sum())),
            ("available_speed_estimates", int(shots["speed_available"].sum())),
        ]
    mismatched = [f"{k} ({quality.get(k)} vs {v})" for k, v in pairs if k in quality and quality[k] != v]
    checks.append(Check(
        "Quality report", not mismatched,
        "all counts match the CSVs" if not mismatched else "mismatch: " + "; ".join(mismatched),
    ))

    # Coordinates fall inside the frame and on finite court values.
    if ball is not None and dataset.image_size:
        w, h = dataset.image_size
        pos = ball[ball["usable"]]
        inside = pos["ball_x"].between(0, w).all() and pos["ball_y"].between(0, h).all()
        checks.append(Check("Ball pixel range", bool(inside), f"all usable positions inside {w} × {h} px"
                            if inside else f"some positions fall outside {w} × {h} px"))
    if players is not None:
        finite = np.isfinite(players[["court_x_m", "court_y_m"]].to_numpy(dtype=float)).all()
        checks.append(Check("Court coordinates", bool(finite), "finite for every player record"
                            if finite else "contain non-finite values"))

    # Files are unchanged since import.
    recorded = manifest.get("files") or {}
    if recorded:
        changed = []
        for name, info in recorded.items():
            path = dataset.spec.data_dir / name
            if not path.is_file() or sha256_file(path) != info.get("sha256"):
                changed.append(name)
        checks.append(Check(
            "Checksums", not changed,
            f"{len(recorded)} files match the import manifest" if not changed
            else "changed since import: " + ", ".join(changed),
        ))
    return checks


def load_dataset(spec: DatasetSpec) -> Dataset:
    problems: list[str] = []
    frames: dict[str, pd.DataFrame | None] = {}
    for name in CSV_FILES:
        df, missing = read_etl_csv(spec.data_dir / name, name)
        if df is None:
            problems.append(f"`{name}` was not found.")
        elif missing:
            problems.append(f"`{name}` is missing columns: {', '.join(missing)}.")
            df = None
        frames[name] = df

    quality = read_json(spec.data_dir / QUALITY_FILE) or {}
    if not quality:
        problems.append(f"`{QUALITY_FILE}` was not found or could not be parsed.")

    calibration = read_json(spec.calibration_path)
    ball = frames["ball_tracking.csv"]
    if ball is not None:
        ball = ball.sort_values("frame").reset_index(drop=True)
        ball["status"] = ball_status(ball)
    players = frames["player_tracking.csv"]
    if players is not None:
        players = players.sort_values(["player_id", "frame"]).reset_index(drop=True)

    etl_parameters, etl_check = _etl_parameters(spec, repository_etl_sha256())
    dataset = Dataset(
        spec=spec,
        ball=ball,
        players=players,
        shots=frames["shot_statistics.csv"],
        summary=frames["player_summary.csv"],
        quality=quality,
        calibration=calibration,
        image_size=_image_size(spec),
        etl_parameters=etl_parameters,
        problems=problems,
        checks=[],
    )
    dataset.checks = [etl_check, *validate(dataset)]
    for check in dataset.checks:
        if not check.passed and check.name != "ETL version":
            problems.append(f"{check.name} check failed: {check.detail}.")
    return dataset
