"""Phase 13.7E.6: evaluate frozen temporal-context predictions.

Retrospective evaluation only.
No inference, prediction changes, or production promotion.
"""

from pathlib import Path
import hashlib
import json
import subprocess

import numpy as np
import pandas as pd

from .evaluate_cached_recovery_v1 import evaluate, git_snapshot


ROOT = Path("output/independent_validation")
CAPTURE = ROOT / "wasb_context_combination_round_001"
BASE = ROOT / "wasb_full_evaluation_round_001"
OUT = ROOT / "wasb_context_evaluation_round_001"

METHODS = ("original", "middle", "mean", "maximum", "consensus")
THRESHOLDS = (0.05, 0.10, 0.20, 0.30, 0.50)

FRAME_KEYS = ["rally", "frame"]
KEYS = FRAME_KEYS + ["method", "threshold"]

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
    require(actual == expected, f"Fingerprint mismatch: {path}")
    INPUT_HASHES[str(path)] = actual


def pct(n, d):
    return 100.0 * n / d if d else np.nan


def groups(df):
    for rally, part in df.groupby("rally", sort=True):
        yield rally, part
    yield "combined", df


def main():
    require(
        not OUT.exists() and not OUT.is_symlink(),
        "Output directory already exists",
    )

    git_before = git_snapshot()
    require(git_before == EXPECTED_GIT, "Existing Git diffs changed")

    script_hash = sha256(__file__)

    print("=== VERIFY FROZEN PREDICTIONS ===")

    verify(
        CAPTURE / "combination_manifest.json",
        "2d8c6f1f66f8ebd385a5f8912aabca9c64160ac7bd25e752b0077199b3bc18f3",
    )

    verify(
        Path(__file__).parent / "combine_wasb_contexts_v1.py",
        "e9b95def2b2bb7aef7938456cbb14f24f1e8ea49b488446bfb76b6a0be1bcf36",
    )

    verify(
        Path(__file__).parent / "evaluate_cached_recovery_v1.py",
        "775b4ac7fe7f858d4fd66305bb9334ed36ed3fd504e97a534eb686e03f65dcaf",
    )

    verify(
        "scripts/evaluate_independent.py",
        "47131498a269da1c4a30a4d8e5400576b8ff7469522e3b1b50da072c9aeb3170",
    )

    verify(
        "configs/tracking_v1_frozen.json",
        "e170666084d1d6823427b2a4918edd8a032e707cca08e73a1fe7c248371e3fa2",
    )

    manifest = json.loads(
        (CAPTURE / "combination_manifest.json").read_text()
    )

    require(
        manifest["annotation_access"] is False
        and manifest["ground_truth_access"] is False
        and manifest["accuracy_evaluated"] is False
        and manifest["neural_inference_executed"] is False,
        "Unexpected combination provenance",
    )

    require(
        manifest["original_decoder_parity_passed"]
        and manifest["configurations"] == 25
        and manifest["frames"] == 408
        and manifest["context_maps"] == 1212,
        "Combination manifest mismatch",
    )

    require(
        manifest["git_diff_fingerprints_after"] == git_before,
        "Git diff provenance mismatch",
    )

    for path, digest in manifest["source_fingerprints"].items():
        verify(path, digest)

    for name, digest in manifest["outputs"].items():
        verify(CAPTURE / name, digest)

    subprocess.run(
        ["shasum", "-a", "256", "-c", "fingerprints.sha256"],
        cwd=CAPTURE,
        check=True,
    )

    print("All frozen prediction inputs verified.")

    # Ground-truth information is accessed only after
    # verification of the frozen predictions.

    verify(
        BASE / "frame_errors.csv",
        "4c1c341e73a49c2f2537fc1fb2f787e10c551a88a547bdff565ce29227536a30",
    )

    verify(
        ROOT / "independent_001/annotations.csv",
        "432121ca22a20d7b106165591d8e9bb4eca6f2e92b4e92b1fc2adba7206545e2",
    )

    verify(
        ROOT / "independent_002/annotations.csv",
        "680fec75d0326ef7ff1458b18878ee9e53d5ef23ff2d5e6c1799f81be2816b78",
    )

    old = pd.read_csv(BASE / "frame_errors.csv").rename(
        columns={"original_frame": "frame"}
    )

    predictions = pd.read_csv(CAPTURE / "combined_predictions.csv")
    candidates = pd.read_csv(CAPTURE / "combined_candidates.csv")

    require(len(old) == 2040, "Original frame count mismatch")
    require(len(predictions) == 10200, "Prediction count mismatch")
    require(len(candidates) == 19949, "Candidate count mismatch")

    require(
        set(predictions["method"]) == set(METHODS)
        and set(predictions["threshold"]) == set(THRESHOLDS),
        "Unexpected configurations",
    )

    require(
        not predictions.duplicated(KEYS).any()
        and not candidates.duplicated(KEYS + ["candidate_rank"]).any(),
        "Duplicate prediction or candidate keys",
    )

    primary = old[old["threshold"].eq(0.30)].copy()

    truth = primary[
        FRAME_KEYS + ["annotation_frame", "status", "truth_x", "truth_y"]
    ]

    require(len(truth) == 408, "Truth frame count mismatch")
    require(not truth.duplicated(FRAME_KEYS).any(), "Duplicate truth keys")

    require(
        truth["status"].value_counts().to_dict() == {
            "visible": 390,
            "uncertain": 14,
            "not_visible": 4,
        },
        "Visibility totals mismatch",
    )

    for threshold in THRESHOLDS:
        other = old[old["threshold"].eq(threshold)]

        pd.testing.assert_frame_equal(
            truth.sort_values(FRAME_KEYS).reset_index(drop=True),
            other[truth.columns].sort_values(FRAME_KEYS).reset_index(drop=True),
            check_dtype=False,
        )

    # Record baseline correctness and original oracle availability.
    primary["baseline_present"] = np.isfinite(
        primary[["prediction_x", "prediction_y"]].to_numpy()
    ).all(axis=1)

    primary["baseline_correct"] = (
        primary["status"].eq("visible")
        & primary["baseline_present"]
        & primary["selected_error_px"].le(10)
    )

    primary["baseline_false"] = (
        primary["baseline_present"]
        & (
            primary["status"].eq("not_visible")
            | (
                primary["status"].eq("visible")
                & ~primary["baseline_correct"]
            )
        )
    )

    old["oracle_correct"] = (
        old["status"].eq("visible")
        & old["minimum_candidate_error_px"].le(10)
    )

    old_oracle = (
        old.groupby(FRAME_KEYS)["oracle_correct"]
        .any()
        .rename("original_any_threshold_oracle")
        .reset_index()
    )

    primary = primary.merge(
        old_oracle, on=FRAME_KEYS, validate="one_to_one"
    )

    primary["previously_unresolved"] = (
        primary["status"].eq("visible")
        & ~primary["original_any_threshold_oracle"]
    )

    require(primary["baseline_correct"].sum() == 312,
            "Baseline correctness mismatch")

    require(primary["baseline_false"].sum() == 10,
            "Baseline false count mismatch")

    require(primary["previously_unresolved"].sum() == 45,
            "Unresolved frame count mismatch")

    require(primary["original_any_threshold_oracle"].sum() == 345,
            "Original cross-threshold oracle mismatch")

    reference = primary[
        FRAME_KEYS + [
            "annotation_frame", "status", "truth_x", "truth_y",
            "baseline_present", "baseline_correct", "baseline_false",
            "original_any_threshold_oracle", "previously_unresolved",
        ]
    ]

    frames = predictions.merge(
        reference, on=FRAME_KEYS, how="left", validate="many_to_one"
    )

    require(frames["status"].notna().all(), "Missing frame alignment")

    require(
        frames.groupby(["method", "threshold"]).size().eq(408).all(),
        "Incomplete configuration",
    )

    coords = frames[["x", "y"]].to_numpy(dtype=float)
    finite = np.isfinite(coords)

    require(
        (finite[:, 0] == finite[:, 1]).all(),
        "Partial prediction coordinates",
    )

    frames["present"] = finite.all(axis=1)

    require(
        np.array_equal(
            frames["present"].to_numpy(),
            frames["detected"].astype(str).str.lower().eq("true").to_numpy(),
        ),
        "Detection flags mismatch",
    )

    require(
        frames["present"].eq(frames["candidate_count"].gt(0)).all(),
        "Candidate presence mismatch",
    )

    visible = frames["status"].eq("visible")

    frames["error_px"] = np.hypot(
        frames["x"] - frames["truth_x"],
        frames["y"] - frames["truth_y"],
    ).where(visible & frames["present"])

    frames["correct_10"] = (
        visible & frames["present"] & frames["error_px"].le(10)
    )

    frames["false_10"] = (
        frames["present"]
        & (
            frames["status"].eq("not_visible")
            | (visible & ~frames["correct_10"])
        )
    )

    # Evaluate every decoded candidate.
    candidates = candidates.merge(
        truth, on=FRAME_KEYS, how="left", validate="many_to_one"
    )

    require(candidates["status"].notna().all(),
            "Missing candidate alignment")

    require(
        np.isfinite(candidates[["x", "y"]].to_numpy()).all(),
        "Nonfinite candidate coordinates",
    )

    candidates["error_px"] = np.hypot(
        candidates["x"] - candidates["truth_x"],
        candidates["y"] - candidates["truth_y"],
    ).where(candidates["status"].eq("visible"))

    selected = candidates[candidates["candidate_rank"].eq(1)]

    require(
        selected["selected"].astype(str).str.lower().eq("true").all(),
        "Rank-one selection mismatch",
    )

    require(
        candidates["selected"].astype(str).str.lower().eq("true")
        .eq(candidates["candidate_rank"].eq(1)).all(),
        "Unexpected selected candidate",
    )

    check = frames[frames["present"]].merge(
        selected[KEYS + ["x", "y"]],
        on=KEYS,
        how="outer",
        validate="one_to_one",
        indicator=True,
        suffixes=("_pred", "_candidate"),
    )

    require(check["_merge"].eq("both").all(),
            "Selected candidate alignment mismatch")

    require(
        np.allclose(
            check[["x_pred", "y_pred"]],
            check[["x_candidate", "y_candidate"]],
            atol=1e-9,
            rtol=0,
        ),
        "Prediction does not match rank-one candidate",
    )

    pool = (
        candidates.groupby(KEYS)
        .agg(
            minimum_candidate_error_px=("error_px", "min"),
            actual_candidate_count=("candidate_rank", "size"),
        )
        .reset_index()
    )

    frames = frames.merge(
        pool, on=KEYS, how="left", validate="one_to_one"
    )

    require(
        frames["actual_candidate_count"].fillna(0)
        .eq(frames["candidate_count"]).all(),
        "Candidate count mismatch",
    )

    for tolerance in (5, 10):
        frames[f"oracle_correct_{tolerance}"] = (
            frames["status"].eq("visible")
            & frames["minimum_candidate_error_px"].le(tolerance)
        )

        correct = frames["error_px"].le(tolerance)

        require(
            not (correct & ~frames[f"oracle_correct_{tolerance}"]).any(),
            "Correct selected observation missing from candidate pool",
        )

    # Reproduce all five original threshold benchmarks.
    control = frames[frames["method"].eq("original")]

    parity = control.merge(
        old,
        on=FRAME_KEYS + ["threshold"],
        validate="one_to_one",
        suffixes=("_new", "_old"),
    )

    require(len(parity) == 2040, "Original control count mismatch")

    require(
        np.allclose(
            parity[["x", "y"]],
            parity[["prediction_x", "prediction_y"]],
            atol=1e-6,
            rtol=0,
            equal_nan=True,
        ),
        "Original prediction coordinate parity failed",
    )

    require(
        np.array_equal(
            parity["candidate_count_new"],
            parity["candidate_count_old"],
        ),
        "Original candidate count parity failed",
    )

    scored = parity["status_new"].eq("visible")

    for new_col, old_col in [
        ("error_px", "selected_error_px"),
        ("minimum_candidate_error_px_new",
         "minimum_candidate_error_px_old"),
    ]:
        a = parity.loc[scored, new_col].to_numpy(dtype=float)
        b = parity.loc[scored, old_col].to_numpy(dtype=float)

        a = np.where(np.isfinite(a), a, np.nan)
        b = np.where(np.isfinite(b), b, np.nan)

        require(
            np.allclose(a, b, atol=1e-6, rtol=0, equal_nan=True),
            f"Original error parity failed: {new_col}",
        )

    print("All five original threshold controls reproduced.")

    # Evaluate every method and threshold.
    comparisons = []
    transitions = []

    for (method, threshold), configuration in frames.groupby(
        ["method", "threshold"], sort=True
    ):
        for rally, part in groups(configuration):
            metrics = evaluate(
                part[["x", "y"]].to_numpy(dtype=float),
                part[["truth_x", "truth_y"]].to_numpy(dtype=float),
                part["status"].to_numpy(),
            )

            metrics.update({
                "rally": rally,
                "method": method,
                "threshold": float(threshold),
            })

            n_visible = metrics["visible"]

            for tolerance in (5, 10):
                oracle = int(part[f"oracle_correct_{tolerance}"].sum())

                metrics[f"oracle_correct_{tolerance}"] = oracle

                metrics[f"oracle_recall_{tolerance}_pct"] = pct(
                    oracle, n_visible
                )

                metrics[f"selection_failures_{tolerance}"] = (
                    oracle - metrics[f"correct_{tolerance}"]
                )

                metrics[f"detector_failures_{tolerance}"] = (
                    n_visible - oracle
                )

            new_correct = part["correct_10"] & ~part["baseline_correct"]
            lost_correct = part["baseline_correct"] & ~part["correct_10"]

            metrics.update({
                "new_correct_10": int(new_correct.sum()),
                "lost_correct_10": int(lost_correct.sum()),
                "net_correct_gain": int(new_correct.sum() - lost_correct.sum()),
                "new_confirmed_false_10": int(
                    (part["false_10"] & ~part["baseline_false"]).sum()
                ),
                "removed_confirmed_false_10": int(
                    (part["baseline_false"] & ~part["false_10"]).sum()
                ),
                "previously_unresolved_frames": int(
                    part["previously_unresolved"].sum()
                ),
                "unresolved_now_correct_10": int(
                    (part["previously_unresolved"] & part["correct_10"]).sum()
                ),
                "unresolved_now_oracle_10": int(
                    (
                        part["previously_unresolved"]
                        & part["oracle_correct_10"]
                    ).sum()
                ),
            })

            metrics["meets_precision_target"] = bool(
                metrics["confirmed_precision_10_pct"] >= 95
            )
            metrics["meets_recall_target"] = bool(
                metrics["recall_10_pct"] >= 75
            )
            metrics["meets_rmse_target"] = bool(metrics["rmse_px"] <= 10)
            metrics["meets_oracle_target"] = bool(
                metrics["oracle_recall_10_pct"] >= 85
            )

            metrics["meets_all_targets"] = all(
                metrics[k] for k in [
                    "meets_precision_target", "meets_recall_target",
                    "meets_rmse_target", "meets_oracle_target",
                ]
            )

            comparisons.append(metrics)

            transitions.append({
                "rally": rally,
                "method": method,
                "threshold": threshold,
                "baseline_correct_retained": int(
                    (part["baseline_correct"] & part["correct_10"]).sum()
                ),
                "baseline_correct_lost": int(lost_correct.sum()),
                "previously_missing_now_correct": int(
                    (new_correct & ~part["baseline_present"]).sum()
                ),
                "previously_wrong_now_correct": int(
                    (new_correct & part["baseline_present"]).sum()
                ),
                "new_confirmed_false": metrics["new_confirmed_false_10"],
                "removed_confirmed_false": metrics["removed_confirmed_false_10"],
            })

    comparison = pd.DataFrame(comparisons)
    transition_table = pd.DataFrame(transitions)

    require(len(comparison) == 75, "Comparison row count mismatch")

    combined = comparison[comparison["rally"].eq("combined")].copy()

    control = combined[
        combined["method"].eq("original")
        & combined["threshold"].eq(0.30)
    ].iloc[0]

    require(
        control["correct_10"] == 312
        and control["false_predictions_10"] == 10
        and control["oracle_correct_10"] == 312
        and round(control["rmse_px"], 3) == 4.716
        and round(control["confirmed_precision_10_pct"], 3) == 96.894,
        "Original benchmark metric parity failed",
    )

    # Retrospective oracle union across thresholds, per method.
    oracle_rows = []

    for method, part in frames.groupby("method"):
        union = (
            part.groupby(FRAME_KEYS)
            .agg(
                selected_union=("correct_10", "any"),
                candidate_union=("oracle_correct_10", "any"),
                previously_unresolved=("previously_unresolved", "first"),
            )
            .reset_index()
        )

        require(len(union) == 408, "Oracle union alignment mismatch")

        oracle_rows.append({
            "method": method,
            "selected_union_correct": int(union["selected_union"].sum()),
            "selected_union_recall_pct": pct(union["selected_union"].sum(), 390),
            "candidate_union_correct": int(union["candidate_union"].sum()),
            "candidate_union_recall_pct": pct(union["candidate_union"].sum(), 390),
            "previously_unresolved_now_selected": int(
                (union["previously_unresolved"] & union["selected_union"]).sum()
            ),
            "previously_unresolved_now_candidate": int(
                (union["previously_unresolved"] & union["candidate_union"]).sum()
            ),
        })

    oracle_summary = pd.DataFrame(oracle_rows)

    original_union = oracle_summary[
        oracle_summary["method"].eq("original")
    ].iloc[0]

    require(
        original_union["selected_union_correct"] == 334
        and original_union["candidate_union_correct"] == 345,
        "Original cross-threshold oracle parity failed",
    )

    unresolved = frames[frames["previously_unresolved"]].copy()

    require(len(unresolved) == 1125, "Unresolved comparison count mismatch")

    require(git_snapshot() == git_before, "Git diffs changed")
    require(sha256(__file__) == script_hash, "Script changed")

    for path, digest in INPUT_HASHES.items():
        require(sha256(path) == digest, f"Input changed: {path}")

    OUT.mkdir(parents=False, exist_ok=False)

    tables = {
        "detector_comparison.csv": comparison,
        "frame_errors.csv": frames,
        "candidate_errors.csv": candidates,
        "baseline_transitions.csv": transition_table,
        "cross_threshold_oracle.csv": oracle_summary,
        "previously_unresolved_frames.csv": unresolved,
    }

    for name, table in tables.items():
        with (OUT / name).open("x") as f:
            table.to_csv(f, index=False)

    result_manifest = {
        "phase": "13.7E.6",
        "diagnostic_data_only": True,
        "ground_truth_used_only_for_evaluation": True,
        "inference_executed": False,
        "predictions_modified": False,
        "production_promotion": False,
        "original_metric_parity_passed": True,
        "configurations": 25,
        "source_fingerprints": INPUT_HASHES,
        "script_sha256": script_hash,
        "git_diff_fingerprints_before": git_before,
        "git_diff_fingerprints_after": git_snapshot(),
        "outputs": {
            name: sha256(OUT / name) for name in tables
        },
    }

    with (OUT / "evaluation_manifest.json").open("x") as f:
        json.dump(result_manifest, f, indent=2, allow_nan=False)

    with (OUT / "fingerprints.sha256").open("x") as f:
        for path in sorted(OUT.iterdir()):
            if path.name != "fingerprints.sha256":
                f.write(f"{sha256(path)}  {path.name}\n")

    columns = [
        "method", "threshold",
        "correct_10", "false_predictions_10",
        "confirmed_precision_10_pct", "recall_10_pct",
        "confirmed_f1_10_pct", "rmse_px", "max_error_px",
        "oracle_recall_10_pct",
        "new_correct_10", "lost_correct_10",
        "meets_all_targets",
    ]

    print("\n=== ALL 25 COMBINED CONFIGURATIONS ===")
    print(combined[columns].round(3).to_string(index=False))

    print("\n=== CONFIGURATIONS MEETING ALL TARGETS ===")

    passing = combined[combined["meets_all_targets"]]

    if passing.empty:
        print("None")
    else:
        print(passing[columns].round(3).to_string(index=False))

    print("\n=== BASELINE TRANSITIONS ===")

    print(
        transition_table[
            transition_table["rally"].eq("combined")
        ].to_string(index=False)
    )

    print("\n=== RECOVERY OF 45 PREVIOUSLY UNRESOLVED FRAMES ===")

    print(combined[[
        "method", "threshold",
        "unresolved_now_correct_10",
        "unresolved_now_oracle_10",
    ]].to_string(index=False))

    print("\n=== CROSS-THRESHOLD ORACLE SUMMARY ===")

    print(oracle_summary.round(3).to_string(index=False))

    print("\n=== PER-RALLY RESULTS AT THRESHOLD 0.30 ===")

    print(
        comparison[
            comparison["threshold"].eq(0.30)
            & ~comparison["rally"].eq("combined")
        ][["rally"] + columns].round(3).to_string(index=False)
    )

    print("\n=== SAVED OUTPUTS ===")

    for name, table in tables.items():
        print(f"{name}: {len(table):,} rows")

    require(git_snapshot() == git_before, "Git diffs changed")

    print("\nFrozen predictions unchanged.")
    print("No neural inference performed.")
    print("No production promotion.")
    print("Git diff fingerprints unchanged.")
    print("Manifest SHA-256:", sha256(OUT / "evaluation_manifest.json"))
    print("Output:", OUT)
    print("\n=== PHASE 13.7E.6 COMPLETE ===")


if __name__ == "__main__":
    main()
