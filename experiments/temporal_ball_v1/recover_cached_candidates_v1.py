"""Phase 13.7A: annotation-free cached WASB recovery.

Only original inference predictions and candidates are used.
Never read annotation or evaluation files.
Recovered coordinates must be actual detector observations.
"""

from pathlib import Path
import hashlib
import json
import os
import subprocess

import numpy as np
import pandas as pd


ROOT = Path("output/independent_validation")
OUT = ROOT / "wasb_cached_recovery_round_001"

BASE_THRESHOLD = 0.30
RECOVERY_THRESHOLDS = (0.20, 0.10, 0.05)
MAX_GAP = 5
GATE_PX = 10.0
MIN_ANCHOR_PEAK = 0.50

RALLIES = {
    "independent_001": {
        "start": 15,
        "end": 314,
        "predictions_sha256":
            "313a27afcf339cb7e982ac3c96d784b456574dc87ff53403f6a1def74f7860fb",
        "candidates_sha256":
            "ffb1682e55630545fbf844e7b977c28fec80f8d957175ff0251a8ce3f98f298c",
    },
    "independent_002": {
        "start": 180,
        "end": 287,
        "predictions_sha256":
            "e2f98a1bd58c5f68d1080eb7a13e3ccdb041d939776f182894aeb6218f95ca36",
        "candidates_sha256":
            "95dfdba7739411678a420b332adf4829bea854cb219145554d483bbce094ba53",
    },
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
    require(actual == expected, f"Fingerprint mismatch: {path}")
    INPUT_HASHES[str(path)] = actual


def git_snapshot():
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")

    return {
        label: hashlib.sha256(
            subprocess.check_output(args, env=env)
        ).hexdigest()
        for label, args in {
            "staged": ["git", "diff", "--cached", "--binary"],
            "unstaged": ["git", "diff", "--binary"],
        }.items()
    }


def choose_candidate(candidates, guide):
    """Highest eligible threshold first; reject ambiguity."""

    for threshold in RECOVERY_THRESHOLDS:
        pool = candidates[
            candidates["threshold"].eq(threshold)
        ].copy()

        if pool.empty:
            continue

        pool["gate_distance_px"] = np.hypot(
            pool["x"] - guide[0],
            pool["y"] - guide[1],
        )

        eligible = pool[
            pool["gate_distance_px"].le(GATE_PX)
        ]

        if len(eligible) > 1:
            return None, "ambiguous_candidates"

        if len(eligible) == 1:
            return eligible.iloc[0], "recovered"

    return None, "no_candidate_within_gate"


def self_test():
    pool = pd.DataFrame([
        {"threshold": 0.20, "x": 103.0, "y": 100.0},
        {"threshold": 0.20, "x": 300.0, "y": 300.0},
        {"threshold": 0.10, "x": 101.0, "y": 100.0},
    ])

    chosen, reason = choose_candidate(pool, (100.0, 100.0))

    require(reason == "recovered", "Recovery smoke test failed")
    require(chosen["threshold"] == 0.20, "Threshold priority failed")
    require(chosen["x"] == 103.0, "Candidate coordinate changed")

    ambiguous = pd.concat([
        pool,
        pd.DataFrame([
            {"threshold": 0.20, "x": 104.0, "y": 100.0}
        ]),
    ], ignore_index=True)

    chosen, reason = choose_candidate(
        ambiguous, (100.0, 100.0)
    )

    require(chosen is None, "Ambiguity rejection failed")
    require(reason == "ambiguous_candidates",
            "Ambiguity reason mismatch")

    chosen, reason = choose_candidate(pool, (0.0, 0.0))

    require(chosen is None, "Distance rejection failed")

    print("Synthetic candidate-selection checks: PASS")


def load_rally(rally, config):
    directory = ROOT / f"wasb_{rally}_round_001"

    predictions_path = directory / "threshold_predictions.csv"
    candidates_path = directory / "threshold_candidates.csv"

    verify(predictions_path, config["predictions_sha256"])
    verify(candidates_path, config["candidates_sha256"])

    predictions = pd.read_csv(predictions_path)
    candidates = pd.read_csv(candidates_path)

    expected_frames = np.arange(
        config["start"], config["end"] + 1
    )

    thresholds = {0.05, 0.10, 0.20, 0.30, 0.50}

    require(
        len(predictions) == len(expected_frames) * 5,
        f"{rally}: incorrect prediction count",
    )

    require(
        set(predictions["threshold"]) == thresholds,
        f"{rally}: threshold mismatch",
    )

    require(
        not predictions.duplicated(
            ["threshold", "frame"]
        ).any(),
        f"{rally}: duplicate prediction keys",
    )

    require(
        not candidates.duplicated(
            ["threshold", "frame", "candidate_rank"]
        ).any(),
        f"{rally}: duplicate candidate keys",
    )

    require(
        candidates["frame"].isin(expected_frames).all(),
        f"{rally}: invalid candidate frame",
    )

    require(
        candidates["threshold"].isin(thresholds).all(),
        f"{rally}: invalid candidate threshold",
    )

    require(
        np.isfinite(
            candidates[[
                "x", "y", "heatmap_mass", "peak_probability"
            ]].to_numpy()
        ).all(),
        f"{rally}: invalid candidate values",
    )

    require(
        candidates["x"].between(0, 1728, inclusive="left").all()
        and candidates["y"].between(
            0, 1080, inclusive="left"
        ).all(),
        f"{rally}: candidate outside image",
    )

    counts = candidates.groupby(
        ["threshold", "frame"]
    ).size().rename("actual_count").reset_index()

    checked = predictions.merge(
        counts,
        on=["threshold", "frame"],
        how="left",
        validate="one_to_one",
    )

    require(
        checked["actual_count"].fillna(0)
        .eq(checked["candidate_count"]).all(),
        f"{rally}: candidate count mismatch",
    )

    base = predictions[
        predictions["threshold"].eq(BASE_THRESHOLD)
    ].sort_values("frame").reset_index(drop=True)

    require(
        np.array_equal(base["frame"], expected_frames),
        f"{rally}: frame alignment mismatch",
    )

    coordinates = base[["x", "y"]].to_numpy()

    finite = np.isfinite(coordinates)

    require(
        (finite[:, 0] == finite[:, 1]).all(),
        f"{rally}: partial coordinates",
    )

    present = finite.all(axis=1)

    require(
        np.array_equal(
            present,
            base["detected"].astype(str)
            .str.lower().eq("true").to_numpy(),
        ),
        f"{rally}: detection flags mismatch",
    )

    require(
        np.array_equal(
            present,
            base["candidate_count"].gt(0).to_numpy(),
        ),
        f"{rally}: baseline presence mismatch",
    )

    require(
        np.isfinite(
            base.loc[present, "peak_probability"]
        ).all(),
        f"{rally}: invalid anchor peaks",
    )

    return base, candidates, present


def recover_rally(rally, config):
    base, candidates, present = load_rally(rally, config)

    result = base[[
        "frame", "x", "y", "score", "peak_probability"
    ]].copy()

    result.insert(0, "rally", rally)

    result["detected"] = present
    result["source"] = np.where(
        present, "baseline", "missing"
    )
    result["source_threshold"] = np.where(
        present, BASE_THRESHOLD, np.nan
    )
    result["source_candidate_rank"] = np.where(
        present, 1.0, np.nan
    )
    result["gate_distance_px"] = np.nan

    audit = []

    anchors = np.flatnonzero(present)
    missing = np.flatnonzero(~present)

    for i in missing:
        frame = int(base.at[i, "frame"])

        entry = {
            "rally": rally,
            "frame": frame,
            "left_anchor": np.nan,
            "right_anchor": np.nan,
            "gap_length": np.nan,
            "guide_x": np.nan,
            "guide_y": np.nan,
            "selected_threshold": np.nan,
            "selected_candidate_rank": np.nan,
            "gate_distance_px": np.nan,
        }

        position = np.searchsorted(anchors, i)

        # No extrapolation before the first or after the last anchor.
        if position == 0 or position == len(anchors):
            entry["decision"] = "unbracketed_gap"
            audit.append(entry)
            continue

        left = int(anchors[position - 1])
        right = int(anchors[position])

        gap = right - left - 1

        entry["left_anchor"] = int(base.at[left, "frame"])
        entry["right_anchor"] = int(base.at[right, "frame"])
        entry["gap_length"] = gap

        if gap > MAX_GAP:
            entry["decision"] = "gap_too_long"
            audit.append(entry)
            continue

        if (
            base.at[left, "peak_probability"] < MIN_ANCHOR_PEAK
            or base.at[right, "peak_probability"] < MIN_ANCHOR_PEAK
        ):
            entry["decision"] = "weak_anchor"
            audit.append(entry)
            continue

        alpha = (i - left) / (right - left)

        a = base.loc[left, ["x", "y"]].to_numpy(dtype=float)
        b = base.loc[right, ["x", "y"]].to_numpy(dtype=float)

        guide = a + alpha * (b - a)

        entry["guide_x"] = float(guide[0])
        entry["guide_y"] = float(guide[1])

        pool = candidates[candidates["frame"].eq(frame)]

        chosen, reason = choose_candidate(pool, guide)

        entry["decision"] = reason

        if chosen is not None:
            result.at[i, "x"] = float(chosen["x"])
            result.at[i, "y"] = float(chosen["y"])
            result.at[i, "score"] = float(chosen["heatmap_mass"])
            result.at[i, "peak_probability"] = float(
                chosen["peak_probability"]
            )
            result.at[i, "detected"] = True
            result.at[i, "source"] = "recovered_candidate"
            result.at[i, "source_threshold"] = float(
                chosen["threshold"]
            )
            result.at[i, "source_candidate_rank"] = int(
                chosen["candidate_rank"]
            )
            result.at[i, "gate_distance_px"] = float(
                chosen["gate_distance_px"]
            )

            entry["selected_threshold"] = float(
                chosen["threshold"]
            )
            entry["selected_candidate_rank"] = int(
                chosen["candidate_rank"]
            )
            entry["gate_distance_px"] = float(
                chosen["gate_distance_px"]
            )

        audit.append(entry)

    # Original detections must remain numerically identical.
    columns = ["x", "y", "score", "peak_probability"]

    require(
        np.array_equal(
            result.loc[present, columns].to_numpy(),
            base.loc[present, columns].to_numpy(),
            equal_nan=True,
        ),
        f"{rally}: baseline observations changed",
    )

    require(
        result.loc[present, "source"].eq("baseline").all(),
        f"{rally}: baseline source changed",
    )

    # Every recovered coordinate must match an actual cached candidate.
    recovered = result[
        result["source"].eq("recovered_candidate")
    ]

    for row in recovered.itertuples(index=False):
        match = candidates[
            candidates["frame"].eq(row.frame)
            & candidates["threshold"].eq(row.source_threshold)
            & candidates["candidate_rank"].eq(
                row.source_candidate_rank
            )
        ]

        require(len(match) == 1, "Recovered candidate key mismatch")

        candidate = match.iloc[0]

        require(
            row.x == candidate["x"] and row.y == candidate["y"],
            "Recovered coordinate does not match cached candidate",
        )

    summary = {
        "rally": rally,
        "frames": len(base),
        "baseline_observations": int(present.sum()),
        "baseline_missing": int((~present).sum()),
        "recovered_observations": len(recovered),
        "final_observations": int(result["detected"].sum()),
        "remaining_missing": int((~result["detected"]).sum()),
        "candidate_records": len(candidates),
    }

    return result, pd.DataFrame(audit), summary


def main():
    require(
        not OUT.exists() and not OUT.is_symlink(),
        f"Output already exists: {OUT}",
    )

    git_before = git_snapshot()
    script_hash = sha256(__file__)

    print("Frozen script SHA-256:", script_hash)
    print("Baseline threshold:", BASE_THRESHOLD)
    print("Recovery thresholds:", RECOVERY_THRESHOLDS)
    print("Maximum gap:", MAX_GAP)
    print("Spatial gate:", GATE_PX)
    print("Minimum anchor peak:", MIN_ANCHOR_PEAK)

    self_test()

    prediction_tables = []
    audit_tables = []
    summaries = []

    for rally, config in RALLIES.items():
        print(f"\nProcessing cached predictions: {rally}")

        result, audit, summary = recover_rally(rally, config)

        prediction_tables.append(result)
        audit_tables.append(audit)
        summaries.append(summary)

    predictions = pd.concat(
        prediction_tables, ignore_index=True
    )
    audit = pd.concat(audit_tables, ignore_index=True)
    summary = pd.DataFrame(summaries)

    require(len(predictions) == 408, "Frame count mismatch")
    require(
        not predictions.duplicated(["rally", "frame"]).any(),
        "Duplicate output frame keys",
    )
    require(
        summary["candidate_records"].sum() == 3923,
        "Original candidate total mismatch",
    )
    require(
        summary["baseline_observations"].sum() == 325,
        "Original baseline observation count mismatch",
    )
    require(len(audit) == 83, "Missing-frame audit count mismatch")
    require(sha256(__file__) == script_hash, "Script changed")

    require(
        git_snapshot() == git_before,
        "Git diff fingerprint changed",
    )

    OUT.mkdir(parents=False, exist_ok=False)

    tables = {
        "recovery_predictions.csv": predictions,
        "recovery_audit.csv": audit,
        "recovery_summary.csv": summary,
    }

    for name, table in tables.items():
        with (OUT / name).open("x") as f:
            table.to_csv(f, index=False)

    manifest = {
        "phase": "13.7A",
        "experiment": OUT.name,
        "diagnostic_footage": True,
        "annotation_access": False,
        "ground_truth_access": False,
        "neural_inference_executed": False,
        "baseline_threshold": BASE_THRESHOLD,
        "recovery_thresholds": RECOVERY_THRESHOLDS,
        "maximum_gap_frames": MAX_GAP,
        "spatial_gate_px": GATE_PX,
        "minimum_anchor_peak": MIN_ANCHOR_PEAK,
        "recursive_recovery": False,
        "extrapolation": False,
        "existing_observations_modified": False,
        "offline_bidirectional_context": True,
        "recovered_coordinates_are_cached_candidates": True,
        "source_fingerprints": INPUT_HASHES,
        "script_sha256": script_hash,
        "git_diff_fingerprints_before": git_before,
        "git_diff_fingerprints_after": git_snapshot(),
        "outputs": {
            name: sha256(OUT / name) for name in tables
        },
    }

    with (OUT / "recovery_manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)

    with (OUT / "fingerprints.sha256").open("x") as f:
        for path in sorted(OUT.iterdir()):
            if path.name != "fingerprints.sha256":
                f.write(f"{sha256(path)}  {path.name}\n")

    print("\n=== RECOVERY SUMMARY ===")
    print(summary.to_string(index=False))

    print("\n=== COMBINED TOTALS ===")
    print(
        summary.drop(columns="rally")
        .sum().to_string()
    )

    print("\n=== RECOVERY DECISIONS ===")
    print(audit["decision"].value_counts().to_string())

    print("\n=== RECOVERED OBSERVATIONS BY THRESHOLD ===")
    print(
        predictions.loc[
            predictions["source"].eq("recovered_candidate"),
            "source_threshold",
        ].value_counts().sort_index().to_string()
    )

    require(
        git_snapshot() == git_before,
        "Git diff fingerprint changed",
    )

    print("\nOriginal observations preserved.")
    print("Every recovered coordinate verified against cached candidates.")
    print("No annotations accessed.")
    print("No neural inference executed.")
    print("Git diff fingerprints unchanged.")
    print(f"Results: {OUT}")
    print("\n=== PHASE 13.7A COMPLETE ===")


if __name__ == "__main__":
    main()
