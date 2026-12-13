"""Research evaluation data for the CourtVision dashboard.

Holds aggregate detector-evaluation metrics, methodology metadata, decisions
and acceptance checks imported by ``import_research.py`` into the gitignored
``dashboard/local_data/research/`` folder. It never holds annotations,
frame-level errors, ground-truth coordinates, heatmaps, video, weights or
third-party code.

Nothing here imports Streamlit, so the importer and the tests share it.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

import data_layer as dl

SCHEMA_VERSION = 1
MANIFEST_NAME = "research_manifest.json"
TOLERANCE_PX = 10
POOL_SCOPE = "combined"          # the 408-frame diagnostic pool
DEV_SCOPE = "development_001"    # the 214-frame development rally

TABLE_COLUMNS: dict[str, list[str]] = {
    "pool_methods.csv": [
        "method_id", "label", "family", "variant", "threshold", "stage", "scope",
        "frames", "visible", "predictions", "visible_predictions", "invisible_predictions",
        "uncertain_predictions", "missing_visible", "correct_10", "incorrect_visible_10",
        "false_predictions_10", "coverage_pct", "precision_10_pct", "confirmed_precision_10_pct",
        "recall_10_pct", "f1_10_pct", "rmse_px", "max_error_px", "precision_5_pct",
        "oracle_recall_10_pct", "source_id",
    ],
    "development_methods.csv": [
        "method_id", "label", "family", "stage", "scope", "frames", "visible", "detections",
        "coverage_pct", "correct_10", "incorrect_10", "missing_visible", "precision_10_pct",
        "confirmed_precision_10_pct", "recall_10_pct", "f1_10_pct", "precision_5_pct",
        "rmse_px", "max_error_px", "source_id",
    ],
    "reconstruction.csv": [
        "method_id", "label", "family", "scope", "base", "positions_before", "positions_after",
        "positions_added", "correct_added", "incorrect_added", "uncertain_added",
        "observations_rejected", "rejected_correct", "derivation", "source_ids",
    ],
    "phase13_8_metrics.csv": [
        "detector_id", "scope", "stage", "frames", "visible", "uncertain", "not_visible",
        "positions", "coverage_pct", "correct_10", "confirmed_false_10", "uncertain_positions",
        "confirmed_precision_pct", "recall_pct", "f1_pct", "rmse_px", "median_error_px",
        "p95_error_px", "max_error_px", "candidate_oracle_recall_pct",
    ],
    "phase13_8_acceptance.csv": [
        "detector_id", "scope", "lost_correct", "new_correct", "new_false", "removed_false",
        "safety_gates_pass", "measurable_improvement", "detector_oracle_target_met",
    ],
    "phase13_8_decisions.csv": [
        "detector_id", "all_scope_safety_pass", "pooled_improvement",
        "preprocessing_eligible_strict", "preprocessing_eligible_pooled_improvement_only",
        "all_scope_detector_oracle_target_met",
    ],
}

# Anything whose name matches one of these must never be imported or published.
FORBIDDEN_NAME_PARTS = (
    "annotation", "frame_errors", "candidate_errors", "real_benchmark_frames", "rejected_observations",
    "cluster_members", "prediction_matches", "pairwise_frame_errors", ".npz", ".mp4", ".avi",
    ".pt", ".pth", ".tar", "vendor_", "heatmap",
)


def research_dir() -> Path:
    """Folder holding the imported research data (overridable for tests)."""
    override = os.environ.get("COURTVISION_RESEARCH_DIR")
    return Path(override) if override else dl.local_data_dir() / "research"


# ---------------------------------------------------------------------------
# Metric definitions (10 px correctness threshold)
# ---------------------------------------------------------------------------


def pct(numerator: float, denominator: float) -> float | None:
    if denominator in (0, None) or any(isinstance(v, float) and math.isnan(v) for v in (numerator, denominator)):
        return None
    return 100.0 * float(numerator) / float(denominator)


def precision_pct(correct: float, visible_predictions: float) -> float | None:
    """Correct predictions ÷ predictions on visible frames (uncertain frames excluded)."""
    return pct(correct, visible_predictions)


def confirmed_precision_pct(correct: float, visible_predictions: float, invisible_predictions: float) -> float | None:
    """Like precision, but predictions on frames annotated "not visible" count as false."""
    return pct(correct, visible_predictions + invisible_predictions)


def recall_pct(correct: float, visible: float) -> float | None:
    """Correct predictions ÷ all visible frames."""
    return pct(correct, visible)


def coverage_pct(predictions: float, frames: float) -> float | None:
    """Frames with any prediction ÷ all frames. Wrong predictions count too."""
    return pct(predictions, frames)


def f1_pct(precision: float | None, recall: float | None) -> float | None:
    """Harmonic mean of (confirmed) precision and recall, as in the Phase 13.8 metrics."""
    if precision is None or recall is None or (precision + recall) == 0:
        return None
    return 2 * precision * recall / (precision + recall)


def _close(a, b, tol: float = 1e-6) -> bool:
    if a is None or b is None or (isinstance(a, float) and math.isnan(a)) or (isinstance(b, float) and math.isnan(b)):
        return (a is None or (isinstance(a, float) and math.isnan(a))) and (b is None or (isinstance(b, float) and math.isnan(b)))
    return abs(float(a) - float(b)) <= tol


def pool_metric_mismatches(df: pd.DataFrame) -> list[str]:
    """Rows whose reported percentages disagree with their own counts."""
    problems = []
    for row in df.itertuples(index=False):
        expected = {
            "precision_10_pct": precision_pct(row.correct_10, row.visible_predictions),
            "confirmed_precision_10_pct": confirmed_precision_pct(row.correct_10, row.visible_predictions, row.invisible_predictions),
            "recall_10_pct": recall_pct(row.correct_10, row.visible),
            "coverage_pct": coverage_pct(row.predictions, row.frames),
        }
        for column, value in expected.items():
            if not _close(getattr(row, column), value):
                problems.append(f"{row.method_id}/{row.scope}: {column} {getattr(row, column)} vs {value}")
        if row.false_predictions_10 != row.incorrect_visible_10 + row.invisible_predictions:
            problems.append(f"{row.method_id}/{row.scope}: false predictions do not add up")
    return problems


def development_metric_mismatches(df: pd.DataFrame) -> list[str]:
    problems = []
    for row in df.itertuples(index=False):
        expected = {
            "precision_10_pct": precision_pct(row.correct_10, row.detections),
            "recall_10_pct": recall_pct(row.correct_10, row.visible),
            "coverage_pct": coverage_pct(row.detections, row.frames),
        }
        for column, value in expected.items():
            if not _close(getattr(row, column), value):
                problems.append(f"{row.method_id}: {column} {getattr(row, column)} vs {value}")
        if row.correct_10 + row.incorrect_10 != row.detections:
            problems.append(f"{row.method_id}: correct and incorrect detections do not add up")
    return problems


def phase13_8_metric_mismatches(df: pd.DataFrame) -> list[str]:
    problems = []
    for row in df.itertuples(index=False):
        if row.positions == 0:
            continue
        prec = pct(row.correct_10, row.correct_10 + row.confirmed_false_10)
        rec = recall_pct(row.correct_10, row.visible)
        for column, value in (("confirmed_precision_pct", prec), ("recall_pct", rec), ("f1_pct", f1_pct(prec, rec))):
            if not _close(getattr(row, column), value):
                problems.append(f"{row.detector_id}/{row.scope}/{row.stage}: {column} {getattr(row, column)} vs {value}")
        if row.positions != row.correct_10 + row.confirmed_false_10 + row.uncertain_positions:
            problems.append(f"{row.detector_id}/{row.scope}/{row.stage}: positions do not add up")
    return problems


# ---------------------------------------------------------------------------
# Writing and loading
# ---------------------------------------------------------------------------


def write_dataset(folder: Path, tables: dict[str, pd.DataFrame], manifest: dict) -> dict:
    """Write tables plus a manifest that records each table's SHA-256 and row count."""
    folder.mkdir(parents=True, exist_ok=True)
    manifest = dict(manifest)
    manifest["schema_version"] = SCHEMA_VERSION
    manifest["tables"] = {}
    for name, table in tables.items():
        if any(part in name.lower() for part in FORBIDDEN_NAME_PARTS):
            raise ValueError(f"refusing to write a table named like private data: {name}")
        missing = [c for c in TABLE_COLUMNS.get(name, []) if c not in table.columns]
        if missing:
            raise ValueError(f"{name} is missing columns: {', '.join(missing)}")
        path = folder / name
        table.to_csv(path, index=False)
        manifest["tables"][name] = {"sha256": dl.sha256_file(path), "rows": int(len(table))}
    (folder / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, default=_json_default) + "\n")
    return manifest


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


@dataclass
class ResearchData:
    folder: Path
    manifest: dict
    tables: dict[str, pd.DataFrame]
    problems: list[str] = field(default_factory=list)
    checks: list[dl.Check] = field(default_factory=list)

    def table(self, name: str) -> pd.DataFrame | None:
        return self.tables.get(name)

    @property
    def methods(self) -> dict[str, dict]:
        return {m["method_id"]: m for m in self.manifest.get("methods", [])}


def fingerprint(folder: Path | None = None) -> str:
    folder = folder or research_dir()
    parts = []
    for path in sorted(folder.glob("*")) if folder.is_dir() else []:
        stat = path.stat()
        parts.append(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}")
    return f"{folder}|" + "|".join(parts)


def load_research(folder: Path | None = None) -> ResearchData | None:
    """Load imported research data, or ``None`` when none has been imported."""
    folder = folder or research_dir()
    manifest = dl.read_json(folder / MANIFEST_NAME)
    if manifest is None:
        return None
    data = ResearchData(folder=folder, manifest=manifest, tables={})
    if manifest.get("schema_version") != SCHEMA_VERSION:
        data.problems.append(f"Research data uses schema {manifest.get('schema_version')}, expected {SCHEMA_VERSION}.")

    changed, missing_tables = [], []
    for name, info in (manifest.get("tables") or {}).items():
        path = folder / name
        if not path.is_file():
            missing_tables.append(name)
            continue
        if dl.sha256_file(path) != info.get("sha256"):
            changed.append(name)
        table = pd.read_csv(path)
        absent = [c for c in TABLE_COLUMNS.get(name, []) if c not in table.columns]
        if absent:
            data.problems.append(f"Research table `{name}` is missing columns: {', '.join(absent)}.")
            continue
        data.tables[name] = table
    for name in TABLE_COLUMNS:
        if name not in (manifest.get("tables") or {}):
            missing_tables.append(name)
    data.checks.append(dl.Check(
        "Checksums", not changed and not missing_tables,
        f"{len(data.tables)} tables match the import manifest" if not changed and not missing_tables
        else "; ".join(filter(None, [
            f"changed since import: {', '.join(changed)}" if changed else "",
            f"missing: {', '.join(sorted(set(missing_tables)))}" if missing_tables else "",
        ])),
    ))

    consistency = []
    if "pool_methods.csv" in data.tables:
        consistency += pool_metric_mismatches(data.tables["pool_methods.csv"])
    if "development_methods.csv" in data.tables:
        consistency += development_metric_mismatches(data.tables["development_methods.csv"])
    if "phase13_8_metrics.csv" in data.tables:
        consistency += phase13_8_metric_mismatches(data.tables["phase13_8_metrics.csv"])
    data.checks.append(dl.Check(
        "Metric consistency", not consistency,
        "every percentage matches its own counts" if not consistency else f"{len(consistency)} mismatches: {consistency[0]}",
    ))

    claims = manifest.get("verified_claims") or []
    failed_claims = [c for c in claims if not c.get("passed")]
    data.checks.append(dl.Check(
        "Source verification", bool(claims) and not failed_claims,
        f"{len(claims)} documented figures re-checked against the evaluation files at import"
        if claims and not failed_claims else f"{len(failed_claims)} of {len(claims)} documented figures failed",
    ))
    sources = manifest.get("sources") or []
    unverified = [s for s in sources if s.get("verification") == "mismatch"]
    data.checks.append(dl.Check(
        "Source fingerprints", not unverified,
        f"{sum(s.get('verification') == 'verified' for s in sources)} of {len(sources)} source files matched "
        "hashes recorded by the research pipeline" if not unverified
        else f"{len(unverified)} source files differ from their recorded hashes",
    ))
    for check in data.checks:
        if not check.passed:
            data.problems.append(f"{check.name} check failed: {check.detail}.")
    return data


# ---------------------------------------------------------------------------
# Views used by the dashboard
# ---------------------------------------------------------------------------


def pool(data: ResearchData, scope: str = POOL_SCOPE) -> pd.DataFrame:
    table = data.tables.get("pool_methods.csv")
    if table is None:
        return pd.DataFrame(columns=TABLE_COLUMNS["pool_methods.csv"])
    return table[table["scope"] == scope].reset_index(drop=True)


def headline(data: ResearchData) -> pd.DataFrame:
    """Headline methods on the 408-frame pool, in manifest order."""
    order = [m["method_id"] for m in data.manifest.get("methods", []) if m.get("headline")]
    rows = pool(data).set_index("method_id")
    present = [m for m in order if m in rows.index]
    return rows.loc[present].reset_index()


def threshold_sweeps(data: ResearchData) -> pd.DataFrame:
    """Detector families evaluated at several confidence thresholds on the pool."""
    rows = pool(data)
    families = {m["method_id"]: m.get("sweep") for m in data.manifest.get("methods", []) if m.get("sweep")}
    out = rows[rows["method_id"].isin(families)].copy()
    out["sweep"] = out["method_id"].map(families)
    return out.sort_values(["sweep", "threshold"]).reset_index(drop=True)


def generalization(data: ResearchData, method_ids: tuple[str, ...] = ("tracking_v1", "original_etl")) -> pd.DataFrame:
    """Selected methods on the development rally and on each diagnostic rally."""
    rows = []
    dev = data.tables.get("development_methods.csv")
    if dev is not None:
        for _, r in dev[dev["method_id"].isin(method_ids)].iterrows():
            rows.append({
                "method_id": r["method_id"], "label": r["label"], "scope": DEV_SCOPE,
                "frames": r["frames"], "visible": r["visible"], "predictions": r["detections"],
                "correct_10": r["correct_10"], "false_10": r["incorrect_10"],
                "confirmed_precision_10_pct": r["confirmed_precision_10_pct"], "recall_10_pct": r["recall_10_pct"],
                "rmse_px": r["rmse_px"], "max_error_px": r["max_error_px"],
            })
    table = data.tables.get("pool_methods.csv")
    if table is not None:
        for _, r in table[table["method_id"].isin(method_ids)].iterrows():
            rows.append({
                "method_id": r["method_id"], "label": r["label"], "scope": r["scope"],
                "frames": r["frames"], "visible": r["visible"], "predictions": r["predictions"],
                "correct_10": r["correct_10"], "false_10": r["false_predictions_10"],
                "confirmed_precision_10_pct": r["confirmed_precision_10_pct"], "recall_10_pct": r["recall_10_pct"],
                "rmse_px": r["rmse_px"], "max_error_px": r["max_error_px"],
            })
    order = {DEV_SCOPE: 0, "independent_001": 1, "independent_002": 2, POOL_SCOPE: 3}
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["order"] = out["scope"].map(order)
    return out.sort_values(["method_id", "order"]).drop(columns="order").reset_index(drop=True)
