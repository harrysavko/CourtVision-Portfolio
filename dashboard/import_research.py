"""Import aggregate research evaluation results into dashboard/local_data/research/.

Reads an explicit allow-list of aggregate evaluation files, manifests,
configurations and decision documents from the research repository. The
research repository is opened read-only, and its files are re-hashed at the end
to prove nothing changed.

The importer then:

1. checks every source file against SHA-256 values that the research pipeline
   recorded in its own fingerprint files and manifests;
2. rebuilds compact tables (methods on the 408-frame diagnostic pool,
   development-rally methods, reconstruction outcomes, and the Phase 13.8
   metrics, acceptance checks and decisions);
3. re-verifies every figure quoted in the decision documents, every
   cross-source equality, and every percentage against its own counts. If any
   check fails, nothing is written.

It never imports annotations, frame-level errors, ground-truth coordinates,
candidate tables, heatmaps, video, model weights or third-party code.

Run from the repository root:

    python dashboard/import_research.py --source ../courtvision
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import data_layer as dl
import research_data as rd

IV = "output/independent_validation"
SOURCES: dict[str, str] = {
    # 408-frame diagnostic pool (same annotations and evaluator for every row)
    "evaluation_v1": f"{IV}/evaluation_v1/comparison.csv",
    "evaluation_v1_reconstruction": f"{IV}/evaluation_v1/reconstruction_only.csv",
    "evaluation_v1_manifest": f"{IV}/evaluation_v1/evaluation_manifest.json",
    "etl_flags_001": f"{IV}/evaluation_v1/independent_001_original_etl.csv",  # ETL flags only; no ground truth
    "etl_flags_002": f"{IV}/evaluation_v1/independent_002_original_etl.csv",
    "wasb_full": f"{IV}/wasb_full_evaluation_round_001/wasb_comparison.csv",
    "wasb_full_manifest": f"{IV}/wasb_full_evaluation_round_001/evaluation_manifest.json",
    "tracknetv2_full": f"{IV}/tracknetv2_full_evaluation_round_001/tracknetv2_comparison.csv",
    "tracknetv2_full_manifest": f"{IV}/tracknetv2_full_evaluation_round_001/evaluation_manifest.json",
    "tracknetv2_capture_manifest": f"{IV}/tracknetv2_independent_001_round_001/capture_manifest.json",  # checkpoint hash only
    "wasb_context": f"{IV}/wasb_context_evaluation_round_001/detector_comparison.csv",
    "wasb_context_manifest": f"{IV}/wasb_context_evaluation_round_001/evaluation_manifest.json",
    "cached_recovery": f"{IV}/wasb_cached_recovery_evaluation_round_001/detector_comparison.csv",
    "cached_recovery_manifest": f"{IV}/wasb_cached_recovery_evaluation_round_001/evaluation_manifest.json",
    "cached_recovery_rejections": f"{IV}/wasb_cached_recovery_evaluation_round_001/rejection_summary.csv",
    # Phase 13.8 guarded reconstruction
    "phase13_8_metrics": f"{IV}/wasb_reconstruction_evaluation_round_001/metrics.csv",
    "phase13_8_acceptance": f"{IV}/wasb_reconstruction_evaluation_round_001/acceptance_checks.csv",
    "phase13_8_decisions": f"{IV}/wasb_reconstruction_evaluation_round_001/detector_decisions.csv",
    "phase13_8_manifest": f"{IV}/wasb_reconstruction_evaluation_round_001/evaluation_manifest.json",
    # Failure analyses (aggregate summaries)
    "complementarity": f"{IV}/detector_complementarity_round_001/state_contingency.csv",
    "complementarity_manifest": f"{IV}/detector_complementarity_round_001/analysis_manifest.json",
    "failure_summary": f"{IV}/detector_failure_comparison_round_002/wasb_failure_summary.csv",
    "failure_manifest": f"{IV}/detector_failure_comparison_round_002/analysis_manifest.json",
    "clusters": f"{IV}/diagnostic_clusters_round_001/cluster_summary.csv",
    "cluster_impact": f"{IV}/diagnostic_clusters_round_001/cluster_prediction_impact.csv",
    "cluster_manifest": f"{IV}/diagnostic_clusters_round_001/cluster_manifest.json",
    "anchors": f"{IV}/diagnostic_anchors_round_001/anchor_summary.csv",
    "anchor_recoveries": f"{IV}/diagnostic_anchors_round_001/combined_recovery_summary.csv",
    "footage_manifest": f"{IV}/footage_manifest.json",
    # Development rally (sample_match_001)
    "dev_comparison": "output/detection_experiments/reconstruction_round_001/comparison.csv",
    "dev_reconstruction_only": "output/detection_experiments/reconstruction_round_001/reconstruction_only.csv",
    "dev_manifest": "output/detection_experiments/reconstruction_round_001/manifest.json",
    "dev_baseline": "output/detection_experiments/baseline_comparison.csv",
    "dev_quality": "output/original/data_quality.json",
    # Configurations, upstream source record and decision documents
    "config_tracking_v1": "configs/tracking_v1_frozen.json",
    "config_wasb_overlapping": "configs/wasb_overlapping_experimental_v1.json",
    "config_wasb_reconstruction": "configs/wasb_reconstruction_experimental_v1.json",
    "wasb_source_manifest": "experiments/temporal_ball_v1/source_manifest.json",
    "doc_tracking_v1_decision": "docs/tracking_v1_validation_decision.md",
    "doc_failure_investigation": "docs/tracking_v1_failure_investigation.md",
    "doc_phase_13_6": "docs/phase_13_6_detector_decision.md",
    "doc_phase_13_7": "docs/phase_13_7_detector_decision.md",
}

SCOPE_IDS = {"independent_001", "independent_002", "combined"}
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class ImportFailure(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Reading and source verification
# ---------------------------------------------------------------------------


def assert_allowed(rel: str) -> None:
    name = rel.lower()
    allowed_exceptions = ("cluster_summary", "cluster_prediction_impact")  # aggregate counts only
    if any(part in name for part in rd.FORBIDDEN_NAME_PARTS) and not any(e in name for e in allowed_exceptions):
        raise ImportFailure(f"refusing to read a private or third-party file: {rel}")


def read_sources(root: Path) -> tuple[dict, dict]:
    """Read every allow-listed source. Returns (contents, sha256 by id)."""
    contents, hashes = {}, {}
    for source_id, rel in SOURCES.items():
        assert_allowed(rel)
        path = root / rel
        if not path.is_file():
            raise ImportFailure(f"missing source {rel}")
        hashes[source_id] = dl.sha256_file(path)
        if rel.endswith(".csv"):
            contents[source_id] = pd.read_csv(path)
        elif rel.endswith(".json"):
            contents[source_id] = json.loads(path.read_text())
        else:
            contents[source_id] = path.read_text()
    return contents, hashes


def recorded_hashes(root: Path, contents: dict) -> dict[str, set[str]]:
    """SHA-256 values the research pipeline recorded, keyed by path relative to the root."""
    recorded: dict[str, set[str]] = {}

    def add(rel: str, value: str) -> None:
        if isinstance(value, str) and SHA_RE.match(value):
            recorded.setdefault(rel, set()).add(value)

    # fingerprints.sha256 files beside imported outputs (bare names are local to that folder)
    for rel in {str(Path(r).parent) for r in SOURCES.values()}:
        fp = root / rel / "fingerprints.sha256"
        if fp.is_file():
            for line in fp.read_text().splitlines():
                parts = line.split()
                if len(parts) == 2:
                    add(f"{rel}/{parts[1]}", parts[0])

    # manifests: bare output names are local to the manifest's folder; path-like keys are root-relative
    def walk(node, folder: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(value, dict) and "sha256" in value and isinstance(value["sha256"], str):
                    target = key if "/" in key else f"{folder}/{key}"
                    add(target.split("courtvision/")[-1], value["sha256"])
                elif isinstance(value, str) and SHA_RE.match(value) and ("." in key):
                    target = key.split("courtvision/")[-1] if "/" in key else f"{folder}/{key}"
                    add(target, value)
                else:
                    walk(value, folder)
        elif isinstance(node, list):
            for item in node:
                walk(item, folder)

    for source_id, rel in SOURCES.items():
        if rel.endswith(".json"):
            walk(contents[source_id], str(Path(rel).parent))

    # the Tracking V1 decision document records the frozen configuration's hash
    doc = contents["doc_tracking_v1_decision"]
    for value in re.findall(r"\b[0-9a-f]{64}\b", doc):
        add(SOURCES["config_tracking_v1"], value)
    return recorded


def verify_sources(hashes: dict, recorded: dict) -> list[dict]:
    out = []
    for source_id, rel in SOURCES.items():
        records = recorded.get(rel, set())
        actual = hashes[source_id]
        if not records:
            status = "unrecorded"
        elif records == {actual} or actual in records and len(records) == 1:
            status = "verified"
        elif actual in records:
            status = "verified"  # one of several records (for example an old and a new manifest) matches
        else:
            status = "mismatch"
        out.append({"id": source_id, "path": rel, "sha256": actual, "verification": status,
                    "recorded_by": len(records)})
    bad = [s["path"] for s in out if s["verification"] == "mismatch"]
    if bad:
        raise ImportFailure("source files differ from their recorded hashes: " + ", ".join(bad))
    return out


# ---------------------------------------------------------------------------
# Table construction
# ---------------------------------------------------------------------------

EVAL_V1_METHODS = {
    "original_ai": ("original_ai", "Original AI (raw YOLOv5)", "Original pipeline", "raw detections", "detector"),
    "original_etl": ("original_etl", "Original ETL", "Original pipeline", "outlier removal + linear interpolation", "final"),
    "primary": ("tracking_v1_primary", "Tracking V1 · primary detections", "Tracking V1", "stage", "primary"),
    "fused": ("tracking_v1_fused", "Tracking V1 · fused detections", "Tracking V1", "stage", "fused"),
    "gap_aware": ("tracking_v1_gap_aware", "Tracking V1 · gap-aware preprocessing", "Tracking V1", "stage", "preprocessed"),
    "tracking_v1": ("tracking_v1", "Tracking V1", "Tracking V1", "fusion + temporal recovery + hybrid_v2", "final"),
}


def _pool_row(r, method_id, label, family, variant, threshold, stage, source_id) -> dict:
    conf = float(r["confirmed_precision_10_pct"])
    rec = float(r["recall_10_pct"])
    return {
        "method_id": method_id, "label": label, "family": family, "variant": variant,
        "threshold": threshold, "stage": stage, "scope": r["rally"],
        "frames": int(r["frames"]), "visible": int(r["visible"]), "predictions": int(r["predictions"]),
        "visible_predictions": int(r["visible_predictions"]), "invisible_predictions": int(r["invisible_predictions"]),
        "uncertain_predictions": int(r["uncertain_predictions"]), "missing_visible": int(r["missing_visible"]),
        "correct_10": int(r["correct_10"]), "incorrect_visible_10": int(r["incorrect_visible_10"]),
        "false_predictions_10": int(r["false_predictions_10"]), "coverage_pct": float(r["coverage_pct"]),
        "precision_10_pct": float(r["precision_10_pct"]), "confirmed_precision_10_pct": conf,
        "recall_10_pct": rec, "f1_10_pct": rd.f1_pct(conf, rec), "rmse_px": float(r["rmse_px"]),
        "max_error_px": float(r["max_error_px"]), "precision_5_pct": float(r["precision_5_pct"]),
        "oracle_recall_10_pct": float(r["oracle_recall_10_pct"]) if "oracle_recall_10_pct" in r and not pd.isna(r["oracle_recall_10_pct"]) else np.nan,
        "source_id": source_id,
    }


def build_pool(c: dict) -> pd.DataFrame:
    rows = []
    for _, r in c["evaluation_v1"].iterrows():
        mid, label, family, variant, stage = EVAL_V1_METHODS[r["method"]]
        rows.append(_pool_row(r, mid, label, family, variant, np.nan, stage, "evaluation_v1"))
    for _, r in c["wasb_full"].iterrows():
        t = float(r["threshold"])
        rows.append(_pool_row(r, f"wasb_original_{t:.2f}", f"WASB original {t:.2f}", "WASB",
                              "non-overlapping windows", t, "detector", "wasb_full"))
    for _, r in c["wasb_context"].iterrows():
        if r["method"] == "original":
            continue  # identical to wasb_full; verified as a cross-check instead
        t = float(r["threshold"])
        rows.append(_pool_row(r, f"wasb_{r['method']}_{t:.2f}", f"WASB {r['method']} {t:.2f}", "WASB",
                              f"overlapping windows · {r['method']} fusion", t, "detector", "wasb_context"))
    for _, r in c["tracknetv2_full"].iterrows():
        t = float(r["threshold"])
        rows.append(_pool_row(r, f"tracknetv2_{t:.2f}", f"TrackNetV2 {t:.2f}", "TrackNetV2",
                              "3-frame windows", t, "detector", "tracknetv2_full"))
    for _, r in c["cached_recovery"].iterrows():
        if r["method"] != "wasb_recovery_v1":
            continue  # the wasb_0.30 control rows duplicate wasb_full; cross-checked instead
        rows.append(_pool_row(r, "wasb_original_0.30_recovery_v1", "WASB 0.30 + Cached Recovery V1", "WASB",
                              "cached-candidate recovery", 0.30, "recovery", "cached_recovery"))
    pool = pd.DataFrame(rows, columns=rd.TABLE_COLUMNS["pool_methods.csv"])
    if set(pool["scope"]) != SCOPE_IDS:
        raise ImportFailure(f"unexpected pool scopes: {sorted(set(pool['scope']))}")
    if pool.duplicated(["method_id", "scope"]).any():
        raise ImportFailure("duplicate method rows in the pool table")
    return pool


DEV_METHODS = {
    "cached_raw": ("original_ai", "Original AI (raw YOLOv5)", "Original pipeline", "detector"),
    "original_etl": ("original_etl", "Original ETL", "Original pipeline", "final"),
    "fusion_temporal_both_input": ("tracking_v1_fused", "Tracking V1 · fused detections", "Tracking V1", "fused"),
    "fusion_temporal_both_clean": ("tracking_v1_gap_aware", "Tracking V1 · gap-aware preprocessing", "Tracking V1", "preprocessed"),
    "fusion_temporal_both_final": ("tracking_v1", "Tracking V1", "Tracking V1", "final"),
}


def dev_counts(c: dict) -> dict:
    m = c["phase13_8_metrics"]
    rows = m[m["scope"] == rd.DEV_SCOPE][["frames", "visible", "uncertain", "not_visible"]].drop_duplicates()
    if len(rows) != 1:
        raise ImportFailure("development-rally frame counts disagree between Phase 13.8 rows")
    return {k: int(v) for k, v in rows.iloc[0].items()}


def build_development(c: dict) -> pd.DataFrame:
    counts = dev_counts(c)
    if counts["not_visible"] != 0:
        raise ImportFailure("development rally has not-visible frames; confirmed precision would differ")
    rows = []
    for _, r in c["dev_comparison"].iterrows():
        if r["method"] not in DEV_METHODS:
            continue
        mid, label, family, stage = DEV_METHODS[r["method"]]
        if int(r["not_visible_predictions"]) != 0:
            raise ImportFailure(f"{r['method']} predicted on not-visible frames")
        prec, rec = float(r["precision_10_pct"]), float(r["recall_10_pct"])
        rows.append({
            "method_id": mid, "label": label, "family": family, "stage": stage, "scope": rd.DEV_SCOPE,
            "frames": counts["frames"], "visible": counts["visible"], "detections": int(r["detections"]),
            "coverage_pct": float(r["coverage_pct"]), "correct_10": int(r["correct_10"]),
            "incorrect_10": int(r["incorrect_10"]), "missing_visible": int(r["missing_visible"]),
            "precision_10_pct": prec,
            # With no not-visible frames, confirmed precision equals precision on this rally.
            "confirmed_precision_10_pct": prec,
            "recall_10_pct": rec, "f1_10_pct": rd.f1_pct(prec, rec), "precision_5_pct": float(r["precision_5_pct"]),
            "rmse_px": float(r["rmse_px"]), "max_error_px": float(r["max_error_px"]), "source_id": "dev_comparison",
        })
    return pd.DataFrame(rows, columns=rd.TABLE_COLUMNS["development_methods.csv"])


def _row(df: pd.DataFrame, **filters) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for key, value in filters.items():
        mask &= df[key] == value
    hit = df[mask]
    if len(hit) != 1:
        raise ImportFailure(f"expected one row for {filters}, found {len(hit)}")
    return hit.iloc[0]


def build_reconstruction(c: dict, pool: pd.DataFrame, dev: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(method_id, label, family, scope, base, before, after, correct_added, incorrect_added,
            uncertain_added, rejected, rejected_correct, derivation, sources):
        rows.append({
            "method_id": method_id, "label": label, "family": family, "scope": scope, "base": base,
            "positions_before": int(before), "positions_after": int(after),
            "positions_added": int(after) - int(before) + int(rejected),
            "correct_added": int(correct_added), "incorrect_added": int(incorrect_added),
            "uncertain_added": int(uncertain_added), "observations_rejected": int(rejected),
            "rejected_correct": int(rejected_correct), "derivation": derivation, "source_ids": sources,
        })

    # Original ETL interpolation, development rally (no outliers were removed on this rally)
    raw, etl = _row(dev, method_id="original_ai"), _row(dev, method_id="original_etl")
    if int(c["dev_quality"]["ball_outliers_removed"]) != 0:
        raise ImportFailure("development-rally ETL removed outliers; added-position derivation would not hold")
    add("original_etl_interpolation", "Original ETL interpolation", "Original pipeline", rd.DEV_SCOPE, "Original AI",
        raw["detections"], etl["detections"], etl["correct_10"] - raw["correct_10"],
        etl["incorrect_10"] - raw["incorrect_10"], 0, 0, 0,
        "Difference between raw detections and ETL output; the ETL removed no outliers, so all raw detections are kept unchanged.",
        "dev_comparison, dev_quality")

    # Original ETL interpolation, 408-frame pool (ETL flags show no outliers on either rally)
    outliers = int(c["etl_flags_001"]["outlier"].sum() + c["etl_flags_002"]["outlier"].sum())
    interpolated = int(c["etl_flags_001"]["interpolated"].sum() + c["etl_flags_002"]["interpolated"].sum())
    if outliers != 0:
        raise ImportFailure("pool ETL removed outliers; added-position derivation would not hold")
    praw, petl = _row(pool, method_id="original_ai", scope="combined"), _row(pool, method_id="original_etl", scope="combined")
    if petl["predictions"] - praw["predictions"] != interpolated:
        raise ImportFailure("pool ETL interpolation count disagrees with its frame flags")
    add("original_etl_interpolation", "Original ETL interpolation", "Original pipeline", "combined", "Original AI",
        praw["predictions"], petl["predictions"], petl["correct_10"] - praw["correct_10"],
        petl["false_predictions_10"] - praw["false_predictions_10"],
        petl["uncertain_predictions"] - praw["uncertain_predictions"], 0, 0,
        "Difference between raw detections and ETL output; ETL flags confirm 0 outliers and the same number of interpolated frames.",
        "evaluation_v1, etl_flags_001, etl_flags_002")

    # Tracking V1 hybrid_v2 reconstruction, development rally
    fin, inp, cln = (_row(dev, method_id=m) for m in ("tracking_v1", "tracking_v1_fused", "tracking_v1_gap_aware"))
    add("tracking_v1_reconstruction", "Tracking V1 reconstruction (hybrid_v2)", "Tracking V1", rd.DEV_SCOPE,
        "Tracking V1 fused detections", inp["detections"], fin["detections"],
        fin["correct_10"] - cln["correct_10"], fin["incorrect_10"] - cln["incorrect_10"], 0,
        inp["detections"] - cln["detections"], inp["correct_10"] - cln["correct_10"],
        "Preprocessing (fused → cleaned) then reconstruction (cleaned → final), from aggregate counts.",
        "dev_comparison, dev_reconstruction_only")

    # Tracking V1 hybrid_v2 reconstruction, 408-frame pool
    pf, pg, pt = (_row(pool, method_id=m, scope="combined") for m in ("tracking_v1_fused", "tracking_v1_gap_aware", "tracking_v1"))
    add("tracking_v1_reconstruction", "Tracking V1 reconstruction (hybrid_v2)", "Tracking V1", "combined",
        "Tracking V1 fused detections", pf["predictions"], pt["predictions"],
        pt["correct_10"] - pg["correct_10"], pt["false_predictions_10"] - pg["false_predictions_10"],
        pt["uncertain_predictions"] - pg["uncertain_predictions"],
        pf["predictions"] - pg["predictions"], pf["correct_10"] - pg["correct_10"],
        "Preprocessing (fused → gap-aware) then reconstruction (gap-aware → final), from aggregate counts.",
        "evaluation_v1, evaluation_v1_reconstruction")

    # Cached Recovery V1 on WASB 0.30, 408-frame pool
    base, rec = _row(pool, method_id="wasb_original_0.30", scope="combined"), _row(pool, method_id="wasb_original_0.30_recovery_v1", scope="combined")
    add("cached_recovery_v1", "Cached Recovery V1", "WASB", "combined", "WASB original 0.30",
        base["predictions"], rec["predictions"], rec["correct_10"] - base["correct_10"],
        rec["false_predictions_10"] - base["false_predictions_10"],
        rec["uncertain_predictions"] - base["uncertain_predictions"], 0, 0,
        "Difference between WASB 0.30 and WASB 0.30 with Cached Recovery V1.", "cached_recovery, cached_recovery_manifest")

    # Phase 13.8 guarded reconstruction (all three rallies pooled)
    m = c["phase13_8_metrics"]
    labels = {"maximum_050": "WASB maximum 0.50", "maximum_030": "WASB maximum 0.30", "original_030": "WASB original 0.30"}
    for detector, label in labels.items():
        r_raw = _row(m, detector_id=detector, scope="all_three_pooled", stage="raw")
        r_flt = _row(m, detector_id=detector, scope="all_three_pooled", stage="filtered")
        r_fin = _row(m, detector_id=detector, scope="all_three_pooled", stage="final")
        add("guarded_wasb_reconstruction", f"Guarded reconstruction on {label}", "WASB", "all_three_pooled",
            label, r_raw["positions"], r_fin["positions"],
            r_fin["correct_10"] - r_flt["correct_10"], r_fin["confirmed_false_10"] - r_flt["confirmed_false_10"],
            r_fin["uncertain_positions"] - r_flt["uncertain_positions"],
            r_raw["positions"] - r_flt["positions"], r_raw["correct_10"] - r_flt["correct_10"],
            "Preprocessing (raw → filtered) then guarded reconstruction (filtered → final) in the Phase 13.8 metrics.",
            "phase13_8_metrics, phase13_8_acceptance")
    return pd.DataFrame(rows, columns=rd.TABLE_COLUMNS["reconstruction.csv"])


def build_findings(c: dict) -> dict:
    sc = c["complementarity"]
    v = sc[(sc["wasb_threshold"] == 0.3) & (sc["tracknet_threshold"] == 0.5) & (sc["status"] == "visible")]
    comp = {}
    for scope, g in v.groupby("rally"):
        w, t = g["state_w"] == "correct", g["state_t"] == "correct"
        comp[scope] = {"both_correct": int(g[w & t]["frames"].sum()), "wasb_only": int(g[w & ~t]["frames"].sum()),
                       "tracknetv2_only": int(g[~w & t]["frames"].sum()), "neither": int(g[~w & ~t]["frames"].sum()),
                       "tracknetv2_fixes_wasb_missing": int(g[(g["state_w"] == "missing") & t]["frames"].sum()),
                       "tracknetv2_fixes_wasb_incorrect": int(g[(g["state_w"] == "incorrect") & t]["frames"].sum())}

    failures = _row(c["failure_summary"], rally="combined").to_dict()
    failures = {k: (float(v) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, (int, np.integer)) else v)
                for k, v in failures.items()}

    cs = c["clusters"]
    clusters_all = cs[cs["scope"] == "all_passes"]
    impact = c["cluster_impact"]
    tv1 = impact[impact["method"] == "tracking_v1"]
    ev = c["evaluation_v1"]
    tv1_false = {r: int(_row(ev, method="tracking_v1", rally=r)["false_predictions_10"]) for r in ("independent_001", "independent_002", "combined")}
    clusters = {
        "definition": {k: c["cluster_manifest"][k] for k in ("radius_px", "minimum_distinct_frames", "incorrect_threshold_px", "algorithm")},
        "total": int(len(clusters_all)),
        "by_rally": clusters_all.groupby("rally").size().astype(int).to_dict(),
        "tracking_v1_false_near_clusters": int(tv1["incorrect_predictions_near_cluster"].sum()),
        "tracking_v1_false_near_clusters_by_rally": tv1.groupby("rally")["incorrect_predictions_near_cluster"].sum().astype(int).to_dict(),
        "tracking_v1_false_total": tv1_false,
        "dominant_cluster_false_frames": clusters_all.groupby("rally")["distinct_false_frames"].max().astype(int).to_dict(),
    }

    a = c["anchors"]
    anchors = {
        "total": int(a["frames"].sum()),
        "correct": int(a[a["anchor_quality"] == "correct"]["frames"].sum()),
        "incorrect": int(a[a["anchor_quality"] == "incorrect"]["frames"].sum()),
        "unscored": int(a[a["anchor_quality"] == "unscored"]["frames"].sum()),
        "by_source": a.groupby(["source", "anchor_quality"])["frames"].sum().astype(int).unstack(fill_value=0).to_dict("index"),
    }
    rr = c["anchor_recoveries"]
    recoveries = {
        "total": int(rr["frames"].sum()),
        "correct": int(rr[rr["reason"] == "accepted_correct"]["frames"].sum()),
        "incorrect": int(rr[rr["reason"] == "accepted_incorrect"]["frames"].sum()),
        "by_anchor_pair": rr.groupby(["anchor_pair_quality", "reason"])["frames"].sum().astype(int).unstack(fill_value=0).to_dict("index"),
    }
    crm = c["cached_recovery_manifest"]
    cached = {
        "recovered_correct": int(crm["recovered_correct_10"]),
        "recovered_confirmed_false": int(crm["recovered_confirmed_false_10"]),
        "recovered_uncertain": int(crm["recovered_uncertain"]),
        "recovered_confirmed_precision_pct": float(crm["recovered_confirmed_precision_10_pct"]),
        "decisions": c["cached_recovery_rejections"].set_index("decision")["frames"].astype(int).to_dict(),
    }
    return {"complementarity": {"wasb_threshold": 0.3, "tracknetv2_threshold": 0.5, **comp},
            "wasb_failures": failures, "clusters": clusters, "anchors": anchors,
            "temporal_recoveries": recoveries, "cached_recovery": cached}


def build_datasets(c: dict) -> tuple[list[dict], dict]:
    m = c["phase13_8_metrics"]
    counts = m.drop_duplicates("scope").set_index("scope")[["frames", "visible", "uncertain", "not_visible"]]
    footage = c["footage_manifest"]["rallies"]
    dev = c["dev_manifest"]
    datasets = [{
        "id": rd.DEV_SCOPE, "label": "Development rally", "role": "Development and tuning",
        **{k: int(v) for k, v in counts.loc[rd.DEV_SCOPE].items()},
        "width": int(dev["width"]), "height": int(dev["height"]), "fps": float(dev["fps"]),
        "video_sha256": dev["video_sha256"],
    }]
    for rally_id, label in (("independent_001", "Diagnostic rally 1"), ("independent_002", "Diagnostic rally 2")):
        f = footage[rally_id]
        datasets.append({
            "id": rally_id, "label": label, "role": "Diagnostic (formerly independent validation)",
            **{k: int(v) for k, v in counts.loc[rally_id].items()},
            "width": int(f["width"]), "height": int(f["height"]), "fps": float(f["fps"]),
            "clip_frames": int(f["frames"]), "start_frame": int(f["start_frame"]), "end_frame": int(f["end_frame"]),
        })
    pool = {"scope": "combined", "label": "Diagnostic pool", **{k: int(v) for k, v in counts.loc["newer_rallies_pooled"].items()}}
    return datasets, pool


def build_detectors(c: dict) -> list[dict]:
    tv1 = c["config_tracking_v1"]
    wasb_cfg = c["config_wasb_overlapping"]
    src = c["wasb_source_manifest"]
    tn_manifest = json.dumps(c["tracknetv2_full_manifest"]) + json.dumps(c["tracknetv2_capture_manifest"])
    tn_ckpt = re.search(r'tracknetv2_tennis_best\.pth\.tar": "([0-9a-f]{64})"', tn_manifest)
    inf = tv1["inference"]
    return [
        {"id": "yolov5_reference", "name": "Reference-implementation YOLOv5 tennis-ball detector",
         "version": "yolo5_last.pt", "weights_sha256": tv1["provenance"]["development_artifact_sha256"]["reference_ai/models/yolo5_last.pt"],
         "settings": "confidence 0.15 at 640 px for the original ETL input",
         "status": "Input to the production baseline"},
        {"id": "original_etl", "name": "Original ETL", "version": "src/transform.py",
         "source_sha256": tv1["provenance"]["pre_refactor_source_sha256"]["src/transform.py"],
         "settings": "outlier removal (isolated jumps > 150 px) and linear interpolation of gaps of at most 3 frames",
         "status": "Production baseline"},
        {"id": "tracking_v1", "name": "Tracking V1", "version": tv1["algorithm_id"],
         "config_sha256": c["_hashes"]["config_tracking_v1"],
         "settings": (f"YOLOv5 primary {inf['primary']['imgsz']} px @ {inf['primary']['confidence']}, fallback "
                      f"{inf['fallback']['imgsz']} px @ {inf['fallback']['confidence']}, temporal recovery from "
                      + ", ".join(f"{s['imgsz']} px @ {s['confidence']}" for s in inf["temporal_recovery"]["candidate_sources"])
                      + f"; {tv1['preprocessing']['algorithm']} preprocessing; {tv1['reconstruction']['algorithm']} "
                      f"reconstruction (max gap {tv1['reconstruction']['max_gap']}); offline and bidirectional"),
         "status": "Rejected for production; frozen"},
        {"id": "wasb", "name": wasb_cfg["model"], "upstream": src["repository"], "upstream_commit": src["commit"],
         "checkpoint_sha256": wasb_cfg["checkpoint_sha256"], "source_license": src["source_license"],
         "checkpoint_usage": wasb_cfg["checkpoint_usage"], "redistribution_rights": "unverified",
         "thresholds_evaluated": c["wasb_full_manifest"]["thresholds"],
         "settings": (f"overlapping windows of {wasb_cfg['window_length']} frames, stride {wasb_cfg['window_stride']}, "
                      f"{wasb_cfg['combination']}, threshold {wasb_cfg['threshold_operator']} {wasb_cfg['threshold']}, "
                      f"{wasb_cfg['candidate_selection']}; non-overlapping 3-frame windows for the original decoder"),
         "status": "Experimental; not promoted"},
        {"id": "tracknetv2", "name": "TrackNetV2 tennis checkpoint (WASB-SBDT model zoo)", "upstream_commit": src["commit"],
         "checkpoint_sha256": tn_ckpt.group(1) if tn_ckpt else None, "redistribution_rights": "unverified",
         "source_licensing": "historical source licensing unresolved",
         "thresholds_evaluated": c["tracknetv2_full_manifest"]["thresholds"], "status": "Evaluated; fusion deferred"},
        {"id": "guarded_reconstruction", "name": c["config_wasb_reconstruction"]["algorithm_id"],
         "config_sha256": c["_hashes"]["config_wasb_reconstruction"],
         "settings": (f"{c['config_wasb_reconstruction']['preprocessing']['algorithm']} preprocessing; "
                      f"{c['config_wasb_reconstruction']['reconstruction']['algorithm']} reconstruction "
                      f"(max gap {c['config_wasb_reconstruction']['reconstruction']['max_gap']}); offline"),
         "status": "Evaluated in Phase 13.8F; not strictly eligible"},
    ]


HEADLINE = [
    ("original_ai", "Input to production (raw detector)"),
    ("original_etl", "Approved baseline"),
    ("tracking_v1", "Rejected"),
    ("wasb_original_0.30", "Reference control"),
    ("wasb_maximum_0.50", "Selected experimental detector"),
    ("wasb_maximum_0.30", "Higher-recall challenger"),
    ("tracknetv2_0.50", "Evaluated · fusion deferred"),
    ("wasb_original_0.30_recovery_v1", "Rejected"),
]
SWEEPS = {"wasb_original_": "WASB original (non-overlapping)", "wasb_maximum_": "WASB maximum (overlapping)",
          "tracknetv2_": "TrackNetV2"}


def build_methods(pool: pd.DataFrame) -> list[dict]:
    status = dict(HEADLINE)
    order = [m for m, _ in HEADLINE]
    methods = []
    for _, r in pool[pool["scope"] == "combined"].iterrows():
        mid = r["method_id"]
        sweep = next((name for prefix, name in SWEEPS.items()
                      if mid.startswith(prefix) and not mid.endswith("recovery_v1")), None)
        methods.append({
            "method_id": mid, "label": r["label"], "family": r["family"], "variant": r["variant"],
            "threshold": None if pd.isna(r["threshold"]) else float(r["threshold"]),
            "status": status.get(mid, "Tracking V1 stage" if mid.startswith("tracking_v1_") else "Evaluated, not selected"),
            "headline": mid in status, "sweep": sweep,
        })
    methods.sort(key=lambda m: (order.index(m["method_id"]) if m["method_id"] in order else len(order), m["method_id"]))
    return methods


def build_decisions(c: dict, pool: pd.DataFrame, dev: pd.DataFrame) -> list[dict]:
    p = lambda mid, col: float(_row(pool, method_id=mid, scope="combined")[col])  # noqa: E731
    acc = c["phase13_8_decisions"]
    return [
        {"subject": "Original ETL", "decision": "Approved production baseline", "basis": "formal",
         "source": SOURCES["doc_tracking_v1_decision"], "quote": "The original ETL remains the production baseline.",
         "evidence": f"Pool: confirmed precision {p('original_etl', 'confirmed_precision_10_pct'):.2f}%, recall {p('original_etl', 'recall_10_pct'):.2f}%"},
        {"subject": "Tracking V1", "decision": "Rejected for production promotion; frozen as experimental", "basis": "formal",
         "source": SOURCES["doc_tracking_v1_decision"], "quote": "REJECTED FOR PRODUCTION PROMOTION.",
         "evidence": (f"Development rally precision {float(_row(dev, method_id='tracking_v1')['precision_10_pct']):.1f}% vs "
                      f"pool confirmed precision {p('tracking_v1', 'confirmed_precision_10_pct'):.2f}% "
                      f"with {int(p('tracking_v1', 'false_predictions_10'))} false predictions")},
        {"subject": "WASB maximum 0.50", "decision": "Selected experimental detector", "basis": "formal",
         "source": SOURCES["doc_phase_13_7"], "quote": "Selected experimental detector",
         "evidence": f"Pool: confirmed precision {p('wasb_maximum_0.50', 'confirmed_precision_10_pct'):.2f}%, recall {p('wasb_maximum_0.50', 'recall_10_pct'):.2f}%, RMSE {p('wasb_maximum_0.50', 'rmse_px'):.2f} px"},
        {"subject": "WASB maximum 0.30", "decision": "Higher-recall experimental challenger", "basis": "formal",
         "source": SOURCES["doc_phase_13_7"], "quote": "Retain Maximum 0.30 as a higher-recall experimental challenger.",
         "evidence": f"Pool: recall {p('wasb_maximum_0.30', 'recall_10_pct'):.2f}%, maximum error {p('wasb_maximum_0.30', 'max_error_px'):.1f} px"},
        {"subject": "TrackNetV2 fusion", "decision": "Deferred", "basis": "formal",
         "source": SOURCES["doc_phase_13_6"], "quote": "Defer TrackNetV2 fusion and additional YOLO inference.",
         "evidence": (f"Pool: TrackNetV2 0.50 recall {p('tracknetv2_0.50', 'recall_10_pct'):.2f}%; correct on "
                      f"{c['_findings']['complementarity']['combined']['tracknetv2_only']} frames WASB 0.30 got wrong, "
                      f"{c['_findings']['complementarity']['combined']['tracknetv2_fixes_wasb_missing']} of its missing detections")},
        {"subject": "Cached Recovery V1", "decision": "Rejected (listed under rejected or deferred approaches)", "basis": "formal",
         "source": SOURCES["doc_phase_13_7"], "quote": "Cached Recovery V1",
         "evidence": f"{int(c['cached_recovery_manifest']['recovered_correct_10'])} of 4 scored recoveries correct "
                     f"({float(c['cached_recovery_manifest']['recovered_confirmed_precision_10_pct']):.0f}%)"},
        {"subject": "Phase 13.8 guarded reconstruction", "decision": "Not strictly eligible for any detector", "basis": "inferred",
         "source": SOURCES["phase13_8_decisions"], "quote": None,
         "evidence": (f"preprocessing_eligible_strict is False for all {len(acc)} detectors; all_scope_safety_pass is "
                      f"{'True' if acc['all_scope_safety_pass'].all() else 'not True'} for all; reconstruction added 0 positions")},
    ]


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def verify_quotes(c: dict, decisions: list[dict]) -> None:
    doc_by_path = {rel: c[sid] for sid, rel in SOURCES.items() if sid.startswith("doc_")}
    for d in decisions:
        if d["basis"] == "formal":
            if d["quote"] is None or _norm(d["quote"]) not in _norm(doc_by_path[d["source"]]):
                raise ImportFailure(f"decision quote not found in {d['source']}: {d['quote']!r}")
    required = {
        "doc_tracking_v1_decision": ["Once the annotated independent rallies are used to guide algorithm development, they become diagnostic/development data."],
        "doc_failure_investigation": ["Both formerly independent rallies are now diagnostic development data.",
                                      "Tracking V1 remains rejected for production."],
        "doc_phase_13_6": ["Original ETL remains the production baseline."],
        "doc_phase_13_7": ["Rejected or deferred approaches", "TrackNetV2 fusion", "Original ETL remains the production baseline."],
    }
    for sid, quotes in required.items():
        for quote in quotes:
            if _norm(quote) not in _norm(c[sid]):
                raise ImportFailure(f"expected statement not found in {SOURCES[sid]}: {quote!r}")


def _get(obj, path: str):
    for part in path.split("."):
        obj = obj[part]
    return obj


def verify_claims(c: dict, pool: pd.DataFrame, dev: pd.DataFrame, recon: pd.DataFrame, findings: dict,
                  datasets: list[dict], pool_counts: dict) -> list[dict]:
    """Figures quoted in decision documents, re-checked against the evaluation files."""
    P = lambda mid, scope="combined": _row(pool, method_id=mid, scope=scope)  # noqa: E731
    D = lambda mid: _row(dev, method_id=mid)  # noqa: E731
    tv1_doc, d136, d137, fail_doc = (SOURCES[k] for k in ("doc_tracking_v1_decision", "doc_phase_13_6", "doc_phase_13_7", "doc_failure_investigation"))
    claims = [
        (tv1_doc, "Development frames", dev_counts(c)["frames"], 214),
        (tv1_doc, "Development visible frames", dev_counts(c)["visible"], 213),
        (tv1_doc, "Tracking V1 development coverage %", D("tracking_v1")["coverage_pct"], 85.514),
        (tv1_doc, "Tracking V1 development RMSE px", D("tracking_v1")["rmse_px"], 3.549),
        (tv1_doc, "Tracking V1 development max error px", D("tracking_v1")["max_error_px"], 8.793),
        (tv1_doc, "Tracking V1 development precision @5 px %", D("tracking_v1")["precision_5_pct"], 89.071),
        (tv1_doc, "Tracking V1 development precision @10 px %", D("tracking_v1")["precision_10_pct"], 100.0),
        (tv1_doc, "Tracking V1 development incorrect @10 px", D("tracking_v1")["incorrect_10"], 0),
        (tv1_doc, "Pool frames", pool_counts["frames"], 408),
        (tv1_doc, "Pool visible frames", pool_counts["visible"], 390),
        (tv1_doc, "Pool uncertain frames", pool_counts["uncertain"], 14),
        (tv1_doc, "Pool not-visible frames", pool_counts["not_visible"], 4),
        (tv1_doc, "Tracking V1 pool coverage %", P("tracking_v1")["coverage_pct"], 81.127),
        (tv1_doc, "Tracking V1 pool RMSE px", P("tracking_v1")["rmse_px"], 354.275),
        (tv1_doc, "Tracking V1 pool max error px", P("tracking_v1")["max_error_px"], 829.504),
        (tv1_doc, "Tracking V1 pool precision @5 px %", P("tracking_v1")["precision_5_pct"], 38.509),
        (tv1_doc, "Tracking V1 pool precision @10 px %", P("tracking_v1")["precision_10_pct"], 49.689),
        (tv1_doc, "Tracking V1 pool recall @10 px %", P("tracking_v1")["recall_10_pct"], 41.026),
        (tv1_doc, "Tracking V1 pool incorrect predictions", P("tracking_v1")["false_predictions_10"], 162),
        (tv1_doc, "Tracking V1 rally 1 RMSE px", P("tracking_v1", "independent_001")["rmse_px"], 379.876),
        (tv1_doc, "Tracking V1 rally 1 precision @10 px %", P("tracking_v1", "independent_001")["precision_10_pct"], 39.924),
        (tv1_doc, "Tracking V1 rally 1 incorrect predictions", P("tracking_v1", "independent_001")["false_predictions_10"], 158),
        (tv1_doc, "Tracking V1 rally 2 RMSE px", P("tracking_v1", "independent_002")["rmse_px"], 204.274),
        (tv1_doc, "Tracking V1 rally 2 precision @10 px %", P("tracking_v1", "independent_002")["precision_10_pct"], 93.220),
        (tv1_doc, "Tracking V1 rally 2 incorrect predictions", P("tracking_v1", "independent_002")["false_predictions_10"], 4),
        (d136, "WASB 0.30 correct detections", P("wasb_original_0.30")["correct_10"], 312),
        (d136, "WASB 0.30 missing visible detections", P("wasb_original_0.30")["missing_visible"], 69),
        (d136, "WASB 0.30 incorrect visible detections", P("wasb_original_0.30")["incorrect_visible_10"], 9),
        (d136, "WASB 0.30 confirmed precision %", P("wasb_original_0.30")["confirmed_precision_10_pct"], 96.894),
        (d136, "WASB 0.30 recall %", P("wasb_original_0.30")["recall_10_pct"], 80.000),
        (d136, "WASB 0.30 RMSE px", P("wasb_original_0.30")["rmse_px"], 4.716),
        (d136, "Complementarity: both correct", _get(findings, "complementarity.combined.both_correct"), 263),
        (d136, "Complementarity: WASB only", _get(findings, "complementarity.combined.wasb_only"), 49),
        (d136, "Complementarity: TrackNetV2 only", _get(findings, "complementarity.combined.tracknetv2_only"), 4),
        (d136, "Complementarity: neither", _get(findings, "complementarity.combined.neither"), 74),
        (d136, "Missing WASB observations recovered by TrackNetV2", _get(findings, "complementarity.combined.tracknetv2_fixes_wasb_missing"), 0),
        (d136, "Failures correct at another threshold", findings["wasb_failures"]["recoverable_selected_other_threshold"], 22),
        (d136, "Failures with a correct candidate only", findings["wasb_failures"]["recoverable_candidate_only"], 11),
        (d136, "Failures with no correct candidate", findings["wasb_failures"]["no_correct_candidate_any_threshold"], 45),
        (d136, "Cross-threshold selected oracle recall %", findings["wasb_failures"]["any_threshold_selected_oracle_recall_pct"], 85.641),
        (d136, "Cross-threshold candidate oracle recall %", findings["wasb_failures"]["any_threshold_candidate_oracle_recall_pct"], 88.462),
        (d137, "Maximum 0.50 correct observations", P("wasb_maximum_0.50")["correct_10"], 323),
        (d137, "Maximum 0.50 confirmed false observations", P("wasb_maximum_0.50")["false_predictions_10"], 11),
        (d137, "Maximum 0.50 confirmed precision %", P("wasb_maximum_0.50")["confirmed_precision_10_pct"], 96.707),
        (d137, "Maximum 0.50 recall %", P("wasb_maximum_0.50")["recall_10_pct"], 82.821),
        (d137, "Maximum 0.50 F1 %", P("wasb_maximum_0.50")["f1_10_pct"], 89.227),
        (d137, "Maximum 0.50 RMSE px", P("wasb_maximum_0.50")["rmse_px"], 4.493),
        (d137, "Maximum 0.50 max error px", P("wasb_maximum_0.50")["max_error_px"], 14.408),
        (d137, "Maximum 0.50 candidate oracle recall %", P("wasb_maximum_0.50")["oracle_recall_10_pct"], 82.821),
        (d137, "Maximum 0.30 correct observations", P("wasb_maximum_0.30")["correct_10"], 332),
        (d137, "Maximum 0.30 confirmed precision %", P("wasb_maximum_0.30")["confirmed_precision_10_pct"], 96.793),
        (d137, "Maximum 0.30 recall %", P("wasb_maximum_0.30")["recall_10_pct"], 85.128),
        (d137, "Maximum 0.30 RMSE px", P("wasb_maximum_0.30")["rmse_px"], 6.846),
        (d137, "Maximum 0.30 max error px", P("wasb_maximum_0.30")["max_error_px"], 90.988),
        (d137, "Maximum 0.30 candidate oracle recall %", P("wasb_maximum_0.30")["oracle_recall_10_pct"], 85.385),
        (fail_doc, "Persistent false-candidate clusters", findings["clusters"]["total"], 11),
        (fail_doc, "Incorrect final predictions near clusters", findings["clusters"]["tracking_v1_false_near_clusters"], 159),
        (fail_doc, "Share of incorrect predictions near clusters %",
         100 * findings["clusters"]["tracking_v1_false_near_clusters"] / findings["clusters"]["tracking_v1_false_total"]["combined"], 98.148),
        (fail_doc, "Rally 1 dominant cluster false frames", findings["clusters"]["dominant_cluster_false_frames"]["independent_001"], 293),
        (fail_doc, "Rally 2 dominant cluster false frames", findings["clusters"]["dominant_cluster_false_frames"]["independent_002"], 76),
        (fail_doc, "Rally 1 incorrect predictions near dominant cluster", findings["clusters"]["tracking_v1_false_near_clusters_by_rally"]["independent_001"], 155),
        (fail_doc, "Total motion anchors", findings["anchors"]["total"], 308),
        (fail_doc, "Correct anchors", findings["anchors"]["correct"], 145),
        (fail_doc, "Incorrect anchors", findings["anchors"]["incorrect"], 155),
        (fail_doc, "Unscored anchors", findings["anchors"]["unscored"], 8),
        (fail_doc, "Selected visible recoveries", findings["temporal_recoveries"]["total"], 26),
        (fail_doc, "Correct recoveries", findings["temporal_recoveries"]["correct"], 17),
        (fail_doc, "Incorrect recoveries", findings["temporal_recoveries"]["incorrect"], 9),
    ]
    out = []
    for source, claim, observed, expected in claims:
        observed = float(observed)
        tolerance = 0.0 if float(expected).is_integer() and observed.is_integer() else 0.0006
        passed = abs(observed - float(expected)) <= tolerance
        out.append({"source": source, "claim": claim, "documented": expected, "observed": round(observed, 6), "passed": passed})
    return out


def cross_checks(c: dict, pool: pd.DataFrame, dev: pd.DataFrame, recon: pd.DataFrame, findings: dict) -> list[dict]:
    """Independent sources that must agree with each other."""
    checks = []

    def check(name: str, passed: bool, detail: str = "") -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    keys = ["correct_10", "confirmed_precision_10_pct", "recall_10_pct", "rmse_px", "max_error_px", "predictions"]
    ctx = c["wasb_context"]
    for scope in SCOPE_IDS:
        base = _row(pool, method_id="wasb_original_0.30", scope=scope)
        for label, other in (("context evaluation", _row(ctx, method="original", threshold=0.3, rally=scope)),
                             ("cached-recovery control", _row(c["cached_recovery"], method="wasb_0.30", rally=scope))):
            check(f"WASB original 0.30 ({scope}) matches the {label}",
                  all(math.isclose(float(base[k]), float(other[k]), abs_tol=1e-9) for k in keys))
    m = c["phase13_8_metrics"]
    for detector, mid in (("maximum_050", "wasb_maximum_0.50"), ("maximum_030", "wasb_maximum_0.30"), ("original_030", "wasb_original_0.30")):
        raw = _row(m, detector_id=detector, scope="newer_rallies_pooled", stage="raw")
        p = _row(pool, method_id=mid, scope="combined")
        check(f"{mid} matches the Phase 13.8 raw stage",
              int(raw["correct_10"]) == int(p["correct_10"])
              and math.isclose(raw["confirmed_precision_pct"], p["confirmed_precision_10_pct"], abs_tol=1e-6)
              and math.isclose(raw["recall_pct"], p["recall_10_pct"], abs_tol=1e-6)
              and math.isclose(raw["rmse_px"], p["rmse_px"], abs_tol=1e-6))
    bench = c["config_tracking_v1"]["development_benchmark"]
    tv1 = _row(dev, method_id="tracking_v1")
    check("Tracking V1 development row matches the frozen configuration's benchmark",
          int(tv1["detections"]) == bench["final_positions"]
          and math.isclose(tv1["coverage_pct"], bench["coverage_pct"], abs_tol=6e-4)
          and math.isclose(tv1["rmse_px"], bench["rmse_px"], abs_tol=6e-4)
          and math.isclose(tv1["recall_10_pct"], bench["recall_10px_pct"], abs_tol=6e-4)
          and int(tv1["incorrect_10"]) == bench["incorrect_positions_10px"])
    raw = _row(dev, method_id="original_ai")
    base = _row(c["dev_baseline"], method="baseline_640_c015_legacy")
    check("Original AI development row is reproduced by the 640 px / 0.15 baseline run",
          int(base["identical_raw_positions"]) == int(raw["detections"]) == int(base["detections"])
          and float(base["confidence"]) == 0.15)
    ro = c["dev_reconstruction_only"]
    tv1_dev = recon[(recon["method_id"] == "tracking_v1_reconstruction") & (recon["scope"] == rd.DEV_SCOPE)].iloc[0]
    check("Tracking V1 development reconstruction matches reconstruction_only.csv",
          (int(ro.iloc[1]["correct_10"]), int(ro.iloc[1]["incorrect_10"])) == (int(tv1_dev["correct_added"]), int(tv1_dev["incorrect_added"])))
    ev_ro = c["evaluation_v1_reconstruction"]
    tv1_pool = recon[(recon["method_id"] == "tracking_v1_reconstruction") & (recon["scope"] == "combined")].iloc[0]
    check("Tracking V1 pool reconstruction matches evaluation_v1 reconstruction_only.csv",
          int(ev_ro["repaired_positions"].sum()) == int(tv1_pool["positions_added"])
          and int(ev_ro["correct_10"].sum()) == int(tv1_pool["correct_added"])
          and int(ev_ro["false_predictions_10"].sum()) == int(tv1_pool["incorrect_added"])
          and int(ev_ro["rejected_observations"].sum()) == int(tv1_pool["observations_rejected"])
          and int(ev_ro["rejected_correct_10"].sum()) == int(tv1_pool["rejected_correct"]))
    cr = recon[recon["method_id"] == "cached_recovery_v1"].iloc[0]
    check("Cached Recovery V1 counts match its evaluation manifest",
          (int(cr["correct_added"]), int(cr["incorrect_added"]), int(cr["uncertain_added"]))
          == (findings["cached_recovery"]["recovered_correct"], findings["cached_recovery"]["recovered_confirmed_false"],
              findings["cached_recovery"]["recovered_uncertain"]))
    recon_stage = m[m["stage"] == "reconstructed"]
    check("Guarded reconstruction placed 0 positions in every scope for every detector",
          int(recon_stage["positions"].sum()) == 0 and len(recon_stage) == 15)
    acc = c["phase13_8_acceptance"]
    for detector in ("maximum_050", "maximum_030", "original_030"):
        row = recon[(recon["method_id"] == "guarded_wasb_reconstruction") & (recon["base"].str.contains(
            {"maximum_050": "maximum 0.50", "maximum_030": "maximum 0.30", "original_030": "original 0.30"}[detector]))].iloc[0]
        removed = int(_row(acc, detector_id=detector, scope="all_three_pooled")["removed_false"])
        check(f"{detector} preprocessing rejections match acceptance checks",
              removed == int(row["observations_rejected"]) - int(row["rejected_correct"]))
    comp = findings["complementarity"]
    check("Complementarity per-rally counts add up to the pooled counts",
          all(comp["independent_001"][k] + comp["independent_002"][k] == comp["combined"][k] for k in comp["combined"]))
    rows_checked = rd.pool_metric_mismatches(pool) + rd.development_metric_mismatches(dev) + rd.phase13_8_metric_mismatches(m)
    check(f"All {len(pool) + len(dev) + len(m)} metric rows recompute from their own counts", not rows_checked,
          rows_checked[0] if rows_checked else "")
    return checks


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run(root: Path, target: Path, force: bool = False) -> dict:
    if target.exists() and any(target.iterdir()) and not force:
        raise ImportFailure(f"{target} already contains research data (use --force to replace it)")
    contents, hashes = read_sources(root)
    contents["_hashes"] = hashes
    sources = verify_sources(hashes, recorded_hashes(root, contents))

    pool = build_pool(contents)
    dev = build_development(contents)
    recon = build_reconstruction(contents, pool, dev)
    findings = build_findings(contents)
    contents["_findings"] = findings
    datasets, pool_counts = build_datasets(contents)
    decisions = build_decisions(contents, pool, dev)
    verify_quotes(contents, decisions)
    claims = verify_claims(contents, pool, dev, recon, findings, datasets, pool_counts)
    checks = cross_checks(contents, pool, dev, recon, findings)
    failed = [c["claim"] for c in claims if not c["passed"]] + [c["check"] for c in checks if not c["passed"]]
    if failed:
        raise ImportFailure("verification failed: " + "; ".join(failed))

    local_manifest = dl.read_json(dl.local_data_dir() / "original" / dl.MANIFEST_NAME) or {}
    dev_set = datasets[0]
    dev_set["same_as_dashboard_dataset"] = (
        "original" if (local_manifest.get("video") or {}).get("sha256") == dev_set["video_sha256"] else None)

    for source_id, rel in SOURCES.items():  # prove the research repository is unchanged
        if dl.sha256_file(root / rel) != hashes[source_id]:
            raise ImportFailure(f"source changed during import: {rel}")

    policy = contents["config_wasb_reconstruction"]["evaluation_policy"]
    manifest = {
        "imported_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "importer": "dashboard/import_research.py",
        "source_root": "../courtvision",
        "sources": sources,
        "datasets": datasets,
        "pool": pool_counts,
        "in_sample": True,
        "metric_definitions": {
            "evaluator": contents["evaluation_v1_manifest"]["metrics"],
            "tolerance_px": rd.TOLERANCE_PX,
            "precision": "Correct predictions ÷ predictions on visible frames.",
            "confirmed_precision": "Correct predictions ÷ predictions on visible and not-visible frames; predictions on frames annotated as not visible count as false.",
            "recall": "Correct predictions ÷ all visible frames.",
            "coverage": "Frames with any prediction ÷ all frames, including wrong predictions.",
            "rmse": "Root-mean-square pixel error pooled over every visible prediction, gross errors included.",
            "oracle_recall": "Best recall any candidate selection could reach, judged retrospectively against ground truth; an upper bound, not a result.",
            "f1": "Harmonic mean of confirmed precision and recall, as in the Phase 13.8 metrics.",
            "uncertain": "Frames annotated as uncertain are excluded from every accuracy metric.",
            "correct": f"A prediction within {rd.TOLERANCE_PX} px (Euclidean, image pixels) of the annotated ball position.",
        },
        "acceptance_policy": {k: policy[k] for k in (
            "tolerance_px", "minimum_confirmed_precision_pct", "minimum_recall_pct", "maximum_rmse_px",
            "require_no_new_confirmed_false_positions", "require_no_lost_correct_raw_positions",
            "apply_acceptance_checks_per_rally_and_pooled", "fallback_if_no_improvement")},
        "acceptance_interpretation": contents["phase13_8_manifest"]["acceptance_interpretation"],
        "detectors": build_detectors(contents),
        "methods": build_methods(pool),
        "decisions": decisions,
        "findings": findings,
        "verified_claims": claims,
        "cross_checks": checks,
        "excluded": [
            "annotation files and any ground-truth coordinates",
            "frame-level error tables and candidate tables",
            "cached heatmaps, predictions and detections",
            "video footage and footage file paths",
            "model weights and third-party source code",
        ],
    }
    tables = {
        "pool_methods.csv": pool,
        "development_methods.csv": dev,
        "reconstruction.csv": recon,
        "phase13_8_metrics.csv": contents["phase13_8_metrics"][rd.TABLE_COLUMNS["phase13_8_metrics.csv"]],
        "phase13_8_acceptance.csv": contents["phase13_8_acceptance"][rd.TABLE_COLUMNS["phase13_8_acceptance.csv"]],
        "phase13_8_decisions.csv": contents["phase13_8_decisions"][rd.TABLE_COLUMNS["phase13_8_decisions.csv"]],
    }
    if target.exists():
        for old in target.iterdir():
            if old.is_file():
                old.unlink()
    return rd.write_dataset(target, tables, manifest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=dl.REPO_ROOT.parent / "courtvision",
                        help="Research repository root (read-only).")
    parser.add_argument("--target", type=Path, default=None, help="Output folder (default: dashboard/local_data/research).")
    parser.add_argument("--force", action="store_true", help="Replace existing imported research data.")
    args = parser.parse_args(argv)
    target = args.target or rd.research_dir()
    try:
        manifest = run(args.source, target, force=args.force)
    except ImportFailure as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    verified = sum(s["verification"] == "verified" for s in manifest["sources"])
    print(f"Imported research data into {target}")
    print(f"  sources: {len(manifest['sources'])} read, {verified} matched hashes recorded by the research pipeline")
    print(f"  documented figures re-verified: {len(manifest['verified_claims'])}; cross-checks: {len(manifest['cross_checks'])}")
    for name, info in manifest["tables"].items():
        print(f"  {name}: {info['rows']} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
