"""Phase 13.7C: retrospective WASB localization diagnostics.

Evaluation only. Never import into inference.
No models loaded and no predictions generated.
"""

from pathlib import Path
import hashlib
import json
import os
import subprocess

import numpy as np
import pandas as pd


ROOT = Path("output/independent_validation")
BASE = ROOT / "wasb_full_evaluation_round_001"
RECOVERY = ROOT / "wasb_cached_recovery_round_001"
EVALUATION = ROOT / "wasb_cached_recovery_evaluation_round_001"

OUT = ROOT / "wasb_localization_diagnostic_round_001"

KEYS = ["rally", "frame"]
INPUT_HASHES = {}

TOLERANCE = 10.0
RESIDUAL_CUTOFFS = (10.0, 20.0, 40.0)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, expected=None):
    actual = sha256(path)

    if expected is not None:
        require(actual == expected, f"Hash mismatch: {path}")

    INPUT_HASHES[str(path)] = actual


def verify_directory(directory):
    subprocess.run(
        ["shasum", "-a", "256", "-c", "fingerprints.sha256"],
        cwd=directory,
        check=True,
    )

    verify(directory / "fingerprints.sha256")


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


def main():
    require(
        not OUT.exists() and not OUT.is_symlink(),
        f"Output already exists: {OUT}",
    )

    git_before = git_snapshot()
    script_hash = sha256(__file__)

    print("=== VERIFY EXISTING EXPERIMENTS ===")

    for directory in [BASE, RECOVERY, EVALUATION]:
        verify_directory(directory)

    verify(
        "configs/tracking_v1_frozen.json",
        "e170666084d1d6823427b2a4918edd8a032e707cca08e73a1fe7c248371e3fa2",
    )

    verify(
        "experiments/temporal_ball_v1/evaluate_cached_recovery_v1.py",
        "775b4ac7fe7f858d4fd66305bb9334ed36ed3fd504e97a534eb686e03f65dcaf",
    )

    verify(
        BASE / "frame_errors.csv",
        "4c1c341e73a49c2f2537fc1fb2f787e10c551a88a547bdff565ce29227536a30",
    )

    verify(
        BASE / "candidate_errors.csv",
        "19898fc8345ec52f87042a542fdcc5c8025d50bea00351c279392d44aeb9ed40",
    )

    verify(
        RECOVERY / "recovery_predictions.csv",
        "c739bfd4a0af769608e7055dfcade8621e6528e84f9436f8c5a3ead9428c3841",
    )

    verify(
        RECOVERY / "recovery_audit.csv",
        "228cb3249622882b53361bf181315dd47230d17eadb35d209da16a27259ec56e",
    )

    manifest_path = EVALUATION / "evaluation_manifest.json"
    verify(manifest_path)

    manifest = json.loads(manifest_path.read_text())

    require(
        manifest["recovered_correct_10"] == 2
        and manifest["recovered_confirmed_false_10"] == 2
        and manifest["recovered_uncertain"] == 1,
        "Previous recovery evaluation mismatch",
    )

    for name, digest in manifest["outputs"].items():
        verify(EVALUATION / name, digest)

    all_frames = pd.read_csv(
        BASE / "frame_errors.csv"
    ).rename(columns={"original_frame": "frame"})

    candidates = pd.read_csv(BASE / "candidate_errors.csv")

    recovered = pd.read_csv(
        EVALUATION / "recovered_observations.csv"
    )

    audit = pd.read_csv(RECOVERY / "recovery_audit.csv")

    require(len(all_frames) == 2040, "Frame count mismatch")
    require(len(candidates) == 3923, "Candidate count mismatch")
    require(len(recovered) == 5, "Recovery count mismatch")

    require(
        not candidates.duplicated(
            KEYS + ["threshold", "candidate_rank"]
        ).any(),
        "Duplicate candidate keys",
    )

    # ----------------------------------------
    # Part 1: Existing WASB 0.30 observations
    # ----------------------------------------

    base = all_frames[
        all_frames["threshold"].eq(0.30)
    ].sort_values(KEYS).reset_index(drop=True)

    require(len(base) == 408, "Baseline frame count mismatch")
    require(not base.duplicated(KEYS).any(),
            "Duplicate baseline keys")

    for rally, group in base.groupby("rally"):
        require(
            np.all(np.diff(group["frame"]) == 1),
            f"{rally}: nonconsecutive frames",
        )

    selected = candidates[
        candidates["threshold"].eq(0.30)
        & candidates["candidate_rank"].eq(1)
    ][KEYS + [
        "peak_probability",
        "heatmap_mass",
        "component_pixels",
        "x",
        "y",
    ]].rename(columns={
        "x": "candidate_x",
        "y": "candidate_y",
    })

    base = base.merge(
        selected,
        on=KEYS,
        how="left",
        validate="one_to_one",
    ).sort_values(KEYS).reset_index(drop=True)

    present = np.isfinite(
        base[["prediction_x", "prediction_y"]].to_numpy()
    ).all(axis=1)

    visible = base["status"].eq("visible")
    invisible = base["status"].eq("not_visible")

    require(
        np.allclose(
            base[["prediction_x", "prediction_y"]],
            base[["candidate_x", "candidate_y"]],
            equal_nan=True,
            atol=1e-7,
            rtol=0,
        ),
        "Selected candidate coordinates disagree",
    )

    base["present"] = present

    base["actual_error_px"] = np.hypot(
        base["prediction_x"] - base["truth_x"],
        base["prediction_y"] - base["truth_y"],
    ).where(visible & present)

    base["outcome"] = np.select(
        [
            visible & present
                & base["actual_error_px"].le(TOLERANCE),
            visible & present
                & base["actual_error_px"].gt(TOLERANCE),
            visible & ~present,
            invisible & present,
            invisible & ~present,
            base["status"].eq("uncertain") & present,
            base["status"].eq("uncertain") & ~present,
        ],
        [
            "correct",
            "incorrect",
            "missing_visible",
            "false_not_visible",
            "missing_not_visible",
            "uncertain_prediction",
            "uncertain_missing",
        ],
        default="invalid",
    )

    require(
        not base["outcome"].eq("invalid").any(),
        "Invalid outcome",
    )

    require(
        base["outcome"].eq("correct").sum() == 312
        and base["outcome"].eq("incorrect").sum() == 9
        and base["outcome"].eq("false_not_visible").sum() == 1,
        "Baseline accuracy parity failed",
    )

    print("Baseline correctness counts reproduced.")

    # Immediate neighboring observations only.
    # The center observation is never used to construct its guide.

    grouped = base.groupby("rally", sort=False)

    for column in [
        "prediction_x",
        "prediction_y",
        "peak_probability",
        "outcome",
    ]:
        base[f"left_{column}"] = grouped[column].shift(1)
        base[f"right_{column}"] = grouped[column].shift(-1)

    base["guide_x"] = (
        base["left_prediction_x"]
        + base["right_prediction_x"]
    ) / 2

    base["guide_y"] = (
        base["left_prediction_y"]
        + base["right_prediction_y"]
    ) / 2

    base["guide_available"] = np.isfinite(
        base[["guide_x", "guide_y"]].to_numpy()
    ).all(axis=1)

    base["strong_neighbor_peaks"] = (
        base["guide_available"]
        & base["left_peak_probability"].ge(0.50)
        & base["right_peak_probability"].ge(0.50)
    )

    base["temporal_residual_px"] = np.hypot(
        base["prediction_x"] - base["guide_x"],
        base["prediction_y"] - base["guide_y"],
    )

    base["guide_error_px"] = np.hypot(
        base["guide_x"] - base["truth_x"],
        base["guide_y"] - base["truth_y"],
    ).where(visible)

    # Candidate availability across all cached thresholds.

    candidates["correct_candidate_10"] = (
        candidates["status"].eq("visible")
        & candidates["error_px"].le(TOLERANCE)
    )

    pool_stats = (
        candidates.groupby(KEYS)
        .agg(
            any_correct_candidate=(
                "correct_candidate_10", "any"
            ),
            minimum_cached_error_px=("error_px", "min"),
        )
        .reset_index()
    )

    base = base.merge(
        pool_stats,
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    base["any_correct_candidate"] = (
        base["any_correct_candidate"].eq(True)
    )

    require(
        base["any_correct_candidate"].sum() == 345,
        "Cross-threshold oracle count mismatch",
    )

    observed = base[base["present"]].copy()

    residual_summary = (
        observed.groupby("outcome")
        .agg(
            observations=("frame", "size"),
            guide_available=("guide_available", "sum"),
            strong_neighbor_peaks=(
                "strong_neighbor_peaks", "sum"
            ),
            median_peak=("peak_probability", "median"),
            median_residual_px=("temporal_residual_px", "median"),
            p95_residual_px=(
                "temporal_residual_px",
                lambda s: s.quantile(0.95),
            ),
            max_residual_px=("temporal_residual_px", "max"),
        )
        .reset_index()
    )

    # Retrospective separability test, not an inference filter.
    # These fixed cutoffs do not generate modified predictions.

    residual_rows = []

    for cutoff in RESIDUAL_CUTOFFS:
        for strong_only in (False, True):
            flagged = (
                observed["temporal_residual_px"].gt(cutoff)
            )

            if strong_only:
                flagged &= observed["strong_neighbor_peaks"]

            residual_rows.append({
                "residual_cutoff_px": cutoff,
                "require_strong_neighbors": strong_only,
                "flagged_correct": int((
                    flagged & observed["outcome"].eq("correct")
                ).sum()),
                "flagged_incorrect": int((
                    flagged & observed["outcome"].eq("incorrect")
                ).sum()),
                "flagged_not_visible": int((
                    flagged
                    & observed["outcome"].eq("false_not_visible")
                ).sum()),
                "flagged_uncertain": int((
                    flagged
                    & observed["outcome"].eq("uncertain_prediction")
                ).sum()),
            })

    residual_cutoffs = pd.DataFrame(residual_rows)

    wrong = base[
        base["outcome"].isin([
            "incorrect",
            "false_not_visible",
        ])
    ].copy()

    require(len(wrong) == 10, "Incorrect observation count mismatch")

    wrong_alternatives = candidates.merge(
        wrong[KEYS],
        on=KEYS,
        how="inner",
        validate="many_to_one",
    )

    # ----------------------------------------
    # Part 2: Diagnose the five new recoveries
    # ----------------------------------------

    guides = audit[
        audit["decision"].eq("recovered")
    ][KEYS + [
        "guide_x",
        "guide_y",
        "left_anchor",
        "right_anchor",
        "gap_length",
    ]]

    detail = recovered.merge(
        guides,
        on=KEYS,
        validate="one_to_one",
    )

    require(len(detail) == 5, "Recovery guide alignment mismatch")

    detail["guide_error_px"] = np.hypot(
        detail["guide_x"] - detail["truth_x"],
        detail["guide_y"] - detail["truth_y"],
    ).where(detail["status"].eq("visible"))

    alternative_candidates = candidates.merge(
        detail[KEYS + [
            "guide_x",
            "guide_y",
            "source_threshold",
            "source_candidate_rank",
        ]],
        on=KEYS,
        validate="many_to_one",
    )

    alternative_candidates["guide_distance_px"] = np.hypot(
        alternative_candidates["x"]
            - alternative_candidates["guide_x"],
        alternative_candidates["y"]
            - alternative_candidates["guide_y"],
    )

    alternative_candidates["within_gate"] = (
        alternative_candidates["guide_distance_px"].le(10.0)
    )

    alternative_candidates["chosen_by_recovery"] = (
        alternative_candidates["threshold"].eq(
            alternative_candidates["source_threshold"]
        )
        & alternative_candidates["candidate_rank"].eq(
            alternative_candidates["source_candidate_rank"]
        )
    )

    require(
        alternative_candidates["chosen_by_recovery"].sum() == 5,
        "Recovered candidate identity mismatch",
    )

    recovery_rows = []

    for row in detail.itertuples(index=False):
        pool = alternative_candidates[
            alternative_candidates["rally"].eq(row.rally)
            & alternative_candidates["frame"].eq(row.frame)
        ]

        correct = pool["correct_candidate_10"]
        same_threshold = pool["threshold"].eq(row.source_threshold)

        best = pool.loc[correct, "guide_distance_px"]

        chosen = pool[pool["chosen_by_recovery"]].iloc[0]

        require(
            abs(chosen["guide_distance_px"] - row.gate_distance_px)
                < 1e-6,
            "Recovery gate distance mismatch",
        )

        recovery_rows.append({
            "rally": row.rally,
            "frame": row.frame,
            "status": row.status,
            "outcome": row.outcome,
            "chosen_rank": row.source_candidate_rank,
            "chosen_error_px": row.recovery_error_px,
            "guide_error_px": row.guide_error_px,
            "chosen_guide_distance_px": row.gate_distance_px,
            "correct_candidates_all_thresholds": int(correct.sum()),
            "correct_candidates_within_gate": int((
                correct & pool["within_gate"]
            ).sum()),
            "correct_same_threshold_within_gate": int((
                correct & same_threshold & pool["within_gate"]
            ).sum()),
            "closest_correct_candidate_to_guide_px": best.min(),
        })

    recovery_summary = pd.DataFrame(recovery_rows)

    # ----------------------------------------
    # Save diagnostics without changing inputs
    # ----------------------------------------

    require(git_snapshot() == git_before,
            "Git diff fingerprint changed")

    require(sha256(__file__) == script_hash,
            "Diagnostic script changed")

    OUT.mkdir(parents=False, exist_ok=False)

    tables = {
        "baseline_localization.csv": base,
        "baseline_incorrect_observations.csv": wrong,
        "baseline_incorrect_candidates.csv": wrong_alternatives,
        "temporal_residual_summary.csv": residual_summary,
        "temporal_residual_cutoffs.csv": residual_cutoffs,
        "recovery_failure_details.csv": recovery_summary,
        "recovery_alternative_candidates.csv": alternative_candidates,
    }

    for name, table in tables.items():
        with (OUT / name).open("x") as f:
            table.to_csv(f, index=False)

    new_manifest = {
        "phase": "13.7C",
        "experiment": OUT.name,
        "diagnostic_data_only": True,
        "inference_executed": False,
        "predictions_modified": False,
        "ground_truth_used_only_for_diagnosis": True,
        "production_promotion": False,
        "recovery_v1_selected_for_integration": False,
        "experimental_baseline_threshold": 0.30,
        "diagnostic_residual_cutoffs_px": RESIDUAL_CUTOFFS,
        "script_sha256": script_hash,
        "source_fingerprints": INPUT_HASHES,
        "git_diff_fingerprints_before": git_before,
        "git_diff_fingerprints_after": git_snapshot(),
        "outputs": {
            name: sha256(OUT / name) for name in tables
        },
    }

    with (OUT / "diagnostic_manifest.json").open("x") as f:
        json.dump(new_manifest, f, indent=2)

    with (OUT / "fingerprints.sha256").open("x") as f:
        for path in sorted(OUT.iterdir()):
            if path.name != "fingerprints.sha256":
                f.write(f"{sha256(path)}  {path.name}\n")

    print("\n=== TEMPORAL RESIDUALS BY OUTCOME ===")
    print(residual_summary.round(3).to_string(index=False))

    print("\n=== DIAGNOSTIC RESIDUAL CUTOFFS ===")
    print(residual_cutoffs.to_string(index=False))

    print("\n=== TEN CONFIRMED FALSE BASELINE OBSERVATIONS ===")

    print(wrong[KEYS + [
        "outcome",
        "actual_error_px",
        "peak_probability",
        "guide_available",
        "temporal_residual_px",
        "guide_error_px",
        "any_correct_candidate",
        "minimum_cached_error_px",
    ]].round(3).to_string(index=False))

    print("\n=== RECOVERY FAILURE INVESTIGATION ===")
    print(recovery_summary.round(3).to_string(index=False))

    print("\n=== ALTERNATIVE CANDIDATES FOR FALSE RECOVERIES ===")

    failed_keys = detail[
        detail["outcome"].eq("incorrect_visible")
    ][KEYS]

    failed_pool = alternative_candidates.merge(
        failed_keys,
        on=KEYS,
        validate="many_to_one",
    )

    interesting = (
        failed_pool["correct_candidate_10"]
        | failed_pool["chosen_by_recovery"]
    )

    print(failed_pool.loc[interesting, KEYS + [
        "threshold",
        "candidate_rank",
        "peak_probability",
        "error_px",
        "guide_distance_px",
        "within_gate",
        "chosen_by_recovery",
    ]].round(3).to_string(index=False))

    print("\n=== SAVED OUTPUTS ===")

    for name, table in tables.items():
        print(f"{name}: {len(table)} rows")

    require(git_snapshot() == git_before,
            "Git diff fingerprint changed")

    print("\nNo predictions modified.")
    print("No inference performed.")
    print("Git diff fingerprints unchanged.")
    print(f"Results: {OUT}")
    print("\n=== PHASE 13.7C COMPLETE ===")


if __name__ == "__main__":
    main()
