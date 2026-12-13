"""Phase 13.7B: evaluate frozen WASB recovery predictions.

Retrospective evaluation only.
No inference, prediction changes, or annotation-derived recovery.
"""

from pathlib import Path
import hashlib
import json
import os
import subprocess

import numpy as np
import pandas as pd


ROOT = Path("output/independent_validation")
RECOVERY = ROOT / "wasb_cached_recovery_round_001"
BASELINE = ROOT / "wasb_full_evaluation_round_001"
OUT = ROOT / "wasb_cached_recovery_evaluation_round_001"

KEYS = ["rally", "frame"]
INPUT_HASHES = {}

EXPECTED_RECOVERY_HASH = (
    "c739bfd4a0af769608e7055dfcade8621e6528e84f9436f8c5a3ead9428c3841"
)

EXPECTED_SCRIPT_HASH = (
    "74da626fbaed4886a7483672886b79ad31c112a6276e9b0ebad36dbdc5323487"
)

EXPECTED_BASELINE_HASH = (
    "4c1c341e73a49c2f2537fc1fb2f787e10c551a88a547bdff565ce29227536a30"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, expected=None):
    actual = sha256(path)

    if expected is not None:
        require(actual == expected, f"Fingerprint mismatch: {path}")

    INPUT_HASHES[str(path)] = actual
    return actual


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


def pct(n, d):
    return 100.0 * n / d if d else np.nan


def groups(df):
    for rally, part in df.groupby("rally", sort=True):
        yield rally, part

    yield "combined", df


def evaluate(prediction, truth, status):
    """Reproduce the original independent evaluator definitions."""

    present = np.isfinite(prediction).all(axis=1)
    visible = status == "visible"
    invisible = status == "not_visible"
    uncertain = status == "uncertain"

    scored = present & visible

    error = np.linalg.norm(prediction - truth, axis=1)
    errors = error[scored]

    require(
        np.isfinite(errors).all(),
        "Invalid visible-frame localization errors",
    )

    fp_invisible = int((present & invisible).sum())

    result = {
        "frames": len(status),
        "visible": int(visible.sum()),
        "predictions": int(present.sum()),
        "coverage_pct": pct(present.sum(), len(status)),
        "visible_predictions": int(scored.sum()),
        "missing_visible": int((visible & ~present).sum()),
        "invisible_predictions": fp_invisible,
        "uncertain_predictions": int((present & uncertain).sum()),
        "rmse_px": (
            float(np.sqrt(np.mean(errors ** 2)))
            if len(errors) else np.nan
        ),
        "max_error_px": (
            float(errors.max()) if len(errors) else np.nan
        ),
    }

    for tolerance in (5, 10):
        correct = int((scored & (error <= tolerance)).sum())
        incorrect = int((scored & (error > tolerance)).sum())

        precision = pct(correct, scored.sum())
        confirmed_precision = pct(
            correct, scored.sum() + fp_invisible
        )
        recall = pct(correct, visible.sum())

        denominator = confirmed_precision + recall

        f1 = (
            2 * confirmed_precision * recall / denominator
            if np.isfinite(denominator) and denominator > 0
            else np.nan
        )

        result.update({
            f"correct_{tolerance}": correct,
            f"incorrect_visible_{tolerance}": incorrect,
            f"false_predictions_{tolerance}":
                incorrect + fp_invisible,
            f"precision_{tolerance}_pct": precision,
            f"confirmed_precision_{tolerance}_pct":
                confirmed_precision,
            f"recall_{tolerance}_pct": recall,
            f"confirmed_f1_{tolerance}_pct": f1,
        })

    return result


def main():
    require(
        not OUT.exists() and not OUT.is_symlink(),
        f"Output already exists: {OUT}",
    )

    git_before = git_snapshot()
    script_hash = sha256(__file__)

    print("=== VERIFY FROZEN INPUTS ===")

    subprocess.run(
        ["shasum", "-a", "256", "-c", "fingerprints.sha256"],
        cwd=RECOVERY,
        check=True,
    )

    verify(
        "experiments/temporal_ball_v1/recover_cached_candidates_v1.py",
        EXPECTED_SCRIPT_HASH,
    )

    verify(
        "scripts/evaluate_independent.py",
        "47131498a269da1c4a30a4d8e5400576b8ff7469522e3b1b50da072c9aeb3170",
    )

    verify(
        "configs/tracking_v1_frozen.json",
        "e170666084d1d6823427b2a4918edd8a032e707cca08e73a1fe7c248371e3fa2",
    )

    manifest_path = RECOVERY / "recovery_manifest.json"
    verify(manifest_path)

    manifest = json.loads(manifest_path.read_text())

    require(
        manifest["annotation_access"] is False
        and manifest["ground_truth_access"] is False
        and manifest["neural_inference_executed"] is False,
        "Recovery provenance mismatch",
    )

    require(
        manifest["script_sha256"] == EXPECTED_SCRIPT_HASH,
        "Recovery script fingerprint mismatch",
    )

    require(
        manifest["git_diff_fingerprints_after"] == git_before,
        "Git diff differs from completed recovery experiment",
    )

    for path, digest in manifest["source_fingerprints"].items():
        verify(path, digest)

    for name, digest in manifest["outputs"].items():
        verify(RECOVERY / name, digest)

    predictions_path = RECOVERY / "recovery_predictions.csv"
    audit_path = RECOVERY / "recovery_audit.csv"

    verify(predictions_path, EXPECTED_RECOVERY_HASH)

    verify(
        audit_path,
        "228cb3249622882b53361bf181315dd47230d17eadb35d209da16a27259ec56e",
    )

    baseline_path = BASELINE / "frame_errors.csv"
    verify(baseline_path, EXPECTED_BASELINE_HASH)

    # Verify annotation provenance during evaluation only.
    verify(
        ROOT / "independent_001/annotations.csv",
        "432121ca22a20d7b106165591d8e9bb4eca6f2e92b4e92b1fc2adba7206545e2",
    )

    verify(
        ROOT / "independent_002/annotations.csv",
        "680fec75d0326ef7ff1458b18878ee9e53d5ef23ff2d5e6c1799f81be2816b78",
    )

    print("\nAll frozen inputs verified.")

    recovery = pd.read_csv(predictions_path)
    audit = pd.read_csv(audit_path)

    all_baseline = pd.read_csv(baseline_path).rename(
        columns={"original_frame": "frame"}
    )

    baseline = all_baseline[
        all_baseline["threshold"].eq(0.30)
    ].copy()

    require(len(recovery) == len(baseline) == 408,
            "Unexpected frame counts")

    require(len(audit) == 83, "Unexpected recovery audit count")

    for frame in [recovery, baseline, audit]:
        require(
            not frame.duplicated(KEYS).any(),
            "Duplicate frame keys",
        )

    joined = baseline.merge(
        recovery,
        on=KEYS,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    require(
        joined["_merge"].eq("both").all()
        and len(joined) == 408,
        "Incomplete baseline/recovery alignment",
    )

    joined = joined.drop(columns="_merge")

    require(
        joined["status"].value_counts().to_dict() == {
            "visible": 390,
            "uncertain": 14,
            "not_visible": 4,
        },
        "Visibility totals mismatch",
    )

    old = joined[["prediction_x", "prediction_y"]].to_numpy()
    new = joined[["x", "y"]].to_numpy()

    old_present = np.isfinite(old).all(axis=1)
    new_present = np.isfinite(new).all(axis=1)

    require(
        np.array_equal(
            new_present,
            joined["detected"].astype(str)
            .str.lower().eq("true").to_numpy(),
        ),
        "Recovery detection flags mismatch",
    )

    recovered = joined["source"].eq("recovered_candidate")

    require(old_present.sum() == 325, "Baseline count mismatch")
    require(new_present.sum() == 330, "Recovery count mismatch")
    require(recovered.sum() == 5, "Recovered count mismatch")

    require(
        not (old_present & ~new_present).any(),
        "Original observation removed",
    )

    require(
        np.allclose(
            old[old_present],
            new[old_present],
            atol=1e-9,
            rtol=0,
        ),
        "Original observation coordinates modified",
    )

    require(
        np.array_equal(
            recovered.to_numpy(),
            new_present & ~old_present,
        ),
        "Recovery source classification mismatch",
    )

    require(
        joined.loc[recovered, "source_threshold"].eq(0.10).all(),
        "Unexpected recovery threshold",
    )

    joined["baseline_present"] = old_present
    joined["recovery_present"] = new_present

    visible = joined["status"].eq("visible")

    joined["baseline_error_px"] = np.hypot(
        joined["prediction_x"] - joined["truth_x"],
        joined["prediction_y"] - joined["truth_y"],
    ).where(visible & old_present)

    joined["recovery_error_px"] = np.hypot(
        joined["x"] - joined["truth_x"],
        joined["y"] - joined["truth_y"],
    ).where(visible & new_present)

    joined["baseline_correct_10"] = (
        visible & old_present
        & joined["baseline_error_px"].le(10)
    )

    joined["recovery_correct_10"] = (
        visible & new_present
        & joined["recovery_error_px"].le(10)
    )

    require(
        joined["baseline_correct_10"].sum() == 312,
        "Previous benchmark correctness mismatch",
    )

    # Retrospective candidate availability across all thresholds.
    all_baseline["candidate_correct_10"] = (
        all_baseline["status"].eq("visible")
        & all_baseline["minimum_candidate_error_px"].le(10)
    )

    candidate_pool = (
        all_baseline.groupby(KEYS)["candidate_correct_10"]
        .any()
        .rename("any_cached_candidate_correct_10")
        .reset_index()
    )

    joined = joined.merge(
        candidate_pool,
        on=KEYS,
        validate="one_to_one",
    )

    require(
        len(joined) == 408
        and joined["any_cached_candidate_correct_10"].sum() == 345,
        "Candidate oracle count mismatch",
    )

    comparison_rows = []

    for rally, part in groups(joined):
        truth = part[["truth_x", "truth_y"]].to_numpy()
        status = part["status"].to_numpy()

        for method, columns in {
            "wasb_0.30": ["prediction_x", "prediction_y"],
            "wasb_recovery_v1": ["x", "y"],
        }.items():
            row = evaluate(
                part[columns].to_numpy(),
                truth,
                status,
            )

            row["rally"] = rally
            row["method"] = method
            comparison_rows.append(row)

    comparison = pd.DataFrame(comparison_rows)

    original = comparison[
        comparison["rally"].eq("combined")
        & comparison["method"].eq("wasb_0.30")
    ].iloc[0]

    require(
        original["correct_10"] == 312
        and original["false_predictions_10"] == 10
        and original["missing_visible"] == 69
        and round(original["rmse_px"], 3) == 4.716
        and round(original["confirmed_precision_10_pct"], 3)
            == 96.894,
        "Original metric parity failed",
    )

    print("Original WASB benchmark parity: PASS")

    joined["outcome"] = np.select(
        [
            joined["status"].eq("uncertain"),
            joined["status"].eq("not_visible")
                & joined["recovery_present"],
            joined["status"].eq("not_visible")
                & ~joined["recovery_present"],
            visible & ~joined["recovery_present"],
            joined["recovery_correct_10"],
            visible & joined["recovery_present"],
        ],
        [
            "uncertain",
            "false_not_visible",
            "correctly_missing_not_visible",
            "missing_visible",
            "correct_10",
            "incorrect_visible",
        ],
        default="invalid",
    )

    require(
        not joined["outcome"].eq("invalid").any(),
        "Invalid evaluation outcome",
    )

    recovered_rows = joined[
        joined["source"].eq("recovered_candidate")
    ].copy()

    correct = int(recovered_rows["outcome"].eq("correct_10").sum())

    false = int(
        recovered_rows["outcome"].isin([
            "incorrect_visible",
            "false_not_visible",
        ]).sum()
    )

    uncertain = int(
        recovered_rows["outcome"].eq("uncertain").sum()
    )

    require(
        correct + false + uncertain == 5,
        "Recovery outcome partition mismatch",
    )

    audit_evaluation = audit.merge(
        joined[
            KEYS + [
                "status",
                "baseline_present",
                "recovery_present",
                "recovery_error_px",
                "outcome",
                "any_cached_candidate_correct_10",
            ]
        ],
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    require(
        len(audit_evaluation) == 83
        and audit_evaluation["status"].notna().all()
        and not audit_evaluation["baseline_present"].any(),
        "Recovery audit alignment mismatch",
    )

    require(
        np.array_equal(
            audit_evaluation["decision"].eq("recovered").to_numpy(),
            audit_evaluation["recovery_present"].to_numpy(),
        ),
        "Recovery audit decisions mismatch",
    )

    audit_evaluation["visible"] = (
        audit_evaluation["status"].eq("visible")
    )

    audit_evaluation["uncertain"] = (
        audit_evaluation["status"].eq("uncertain")
    )

    audit_evaluation["not_visible"] = (
        audit_evaluation["status"].eq("not_visible")
    )

    rejection_summary = (
        audit_evaluation.groupby("decision")
        .agg(
            frames=("frame", "size"),
            visible=("visible", "sum"),
            uncertain=("uncertain", "sum"),
            not_visible=("not_visible", "sum"),
            correct_cached_candidate_available=(
                "any_cached_candidate_correct_10", "sum"
            ),
        )
        .reset_index()
    )

    require(
        rejection_summary["frames"].sum() == 83,
        "Recovery decision totals mismatch",
    )

    require(
        git_snapshot() == git_before,
        "Git diff fingerprint changed",
    )

    require(sha256(__file__) == script_hash,
            "Evaluation script changed")

    # Only create outputs after all structural checks pass.
    OUT.mkdir(parents=False, exist_ok=False)

    tables = {
        "detector_comparison.csv": comparison,
        "frame_errors.csv": joined,
        "recovered_observations.csv": recovered_rows,
        "recovery_audit_evaluation.csv": audit_evaluation,
        "rejection_summary.csv": rejection_summary,
    }

    for name, table in tables.items():
        with (OUT / name).open("x") as f:
            table.to_csv(f, index=False)

    new_manifest = {
        "phase": "13.7B",
        "experiment": OUT.name,
        "diagnostic_data_only": True,
        "inference_executed": False,
        "predictions_modified": False,
        "ground_truth_used_only_for_evaluation": True,
        "production_promotion": False,
        "recovered_correct_10": correct,
        "recovered_confirmed_false_10": false,
        "recovered_uncertain": uncertain,
        "recovered_confirmed_precision_10_pct": (
            pct(correct, correct + false)
            if correct + false else None
        ),
        "source_fingerprints": INPUT_HASHES,
        "script_sha256": script_hash,
        "git_diff_fingerprints_before": git_before,
        "git_diff_fingerprints_after": git_snapshot(),
        "outputs": {
            name: sha256(OUT / name) for name in tables
        },
    }

    with (OUT / "evaluation_manifest.json").open("x") as f:
        json.dump(new_manifest, f, indent=2)

    with (OUT / "fingerprints.sha256").open("x") as f:
        for path in sorted(OUT.iterdir()):
            if path.name != "fingerprints.sha256":
                f.write(f"{sha256(path)}  {path.name}\n")

    print("\n=== BASELINE VS RECOVERY ===")

    columns = [
        "rally",
        "method",
        "predictions",
        "coverage_pct",
        "correct_10",
        "false_predictions_10",
        "confirmed_precision_10_pct",
        "recall_10_pct",
        "confirmed_f1_10_pct",
        "rmse_px",
        "max_error_px",
        "missing_visible",
    ]

    print(
        comparison[columns].round(3).to_string(index=False)
    )

    print("\n=== FIVE RECOVERED OBSERVATIONS ===")

    print(
        recovered_rows[
            KEYS + [
                "status",
                "source_threshold",
                "source_candidate_rank",
                "gate_distance_px",
                "recovery_error_px",
                "outcome",
            ]
        ].round(3).to_string(index=False)
    )

    print("\n=== RECOVERY ACCURACY ===")
    print("Correct at 10 px:", correct)
    print("Confirmed false:", false)
    print("Uncertain:", uncertain)
    print("Confirmed precision:", pct(correct, correct + false))

    print("\n=== RECOVERY DECISION INVESTIGATION ===")

    print(rejection_summary.to_string(index=False))

    print("\n=== SAVED OUTPUTS ===")

    for name, table in tables.items():
        print(f"{name}: {len(table)} rows")

    require(
        sha256(predictions_path) == EXPECTED_RECOVERY_HASH,
        "Frozen recovery predictions changed",
    )

    require(
        git_snapshot() == git_before,
        "Git diff fingerprint changed",
    )

    print("\nFrozen recovery predictions unchanged.")
    print("Git diff fingerprints unchanged.")
    print("No neural inference performed.")
    print("No production promotion.")
    print(f"Results: {OUT}")
    print("\n=== PHASE 13.7B COMPLETE ===")


if __name__ == "__main__":
    main()
