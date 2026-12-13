"""Phase 13.6E: cached baseline overlap and failure analysis.

Retrospective evaluation only.
Never use these annotation-derived results during inference.
"""

from pathlib import Path
import hashlib
import json
import subprocess
import os

import numpy as np
import pandas as pd


ROOT = Path("output/independent_validation")
PREVIOUS = ROOT / "detector_complementarity_round_001"
OUT = ROOT / "detector_failure_comparison_round_002"

BASELINE = ROOT / "evaluation_v1/frame_errors.csv"
WASB = ROOT / "wasb_full_evaluation_round_001/frame_errors.csv"

KEYS = ["rally", "original_frame"]

TRUTH = [
    "annotation_frame",
    "status",
    "truth_x",
    "truth_y",
]

THRESHOLDS = (0.05, 0.10, 0.20, 0.30, 0.50)

BASELINE_COUNTS = {
    "original_ai": 59,
    "original_etl": 85,
    "primary": 125,
    "fused": 162,
    "gap_aware": 159,
    "tracking_v1": 160,
}

EXPECTED_WASB = {
    0.05: 325,
    0.10: 328,
    0.20: 320,
    0.30: 312,
    0.50: 302,
}

INPUT_HASHES = {}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, expected=None):
    path = Path(path)
    digest = sha256(path)

    if expected is not None:
        require(digest == expected, f"Hash mismatch: {path}")

    INPUT_HASHES[str(path)] = digest
    return digest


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


def pct(n, d):
    return 100.0 * n / d if d else np.nan


def groups(df):
    for rally, part in df.groupby("rally", sort=True):
        yield rally, part

    yield "combined", df


def classify(df):
    df = df.copy()

    coords = df[["prediction_x", "prediction_y"]].to_numpy()

    finite = np.isfinite(coords)

    require(
        (finite[:, 0] == finite[:, 1]).all(),
        "Partial prediction coordinates",
    )

    df["present"] = finite.all(axis=1)

    visible = df["status"].eq("visible")

    error = np.hypot(
        df["prediction_x"] - df["truth_x"],
        df["prediction_y"] - df["truth_y"],
    )

    scored = visible & df["present"]

    require(
        np.isfinite(error[scored]).all(),
        "Invalid visible errors",
    )

    df["error_px"] = error.where(scored)

    df["correct"] = scored & error.le(10.0)

    df["state"] = np.select(
        [
            df["correct"],
            scored & ~df["correct"],
            visible & ~df["present"],
            df["status"].eq("uncertain") & df["present"],
            df["status"].eq("uncertain") & ~df["present"],
            df["status"].eq("not_visible") & df["present"],
            df["status"].eq("not_visible") & ~df["present"],
        ],
        [
            "correct",
            "incorrect",
            "missing",
            "uncertain_prediction",
            "uncertain_missing",
            "not_visible_false",
            "not_visible_missing",
        ],
        default="invalid",
    )

    require(
        not df["state"].eq("invalid").any(),
        "Unexpected annotation state",
    )

    return df


def align(reference, other):
    a = reference.sort_values(KEYS).reset_index(drop=True)
    b = other.sort_values(KEYS).reset_index(drop=True)

    require(len(a) == len(b) == 408, "Frame count mismatch")

    require(not a.duplicated(KEYS).any(), "Duplicate reference keys")
    require(not b.duplicated(KEYS).any(), "Duplicate comparison keys")

    pd.testing.assert_frame_equal(
        a[KEYS + TRUTH],
        b[KEYS + TRUTH],
        check_dtype=False,
        check_exact=True,
    )

    return a, b


def load_wasb():
    df = pd.read_csv(WASB)
    require(len(df) == 2040, "Unexpected WASB frame count")

    require(
        set(df["threshold"]) == set(THRESHOLDS),
        "Unexpected WASB thresholds",
    )

    results = {}
    reference = None

    for threshold in THRESHOLDS:
        part = df[df["threshold"].eq(threshold)].copy()

        part = classify(part)

        part["oracle_correct"] = (
            part["status"].eq("visible")
            & part["minimum_candidate_error_px"].le(10.0)
        )

        part = part.sort_values(KEYS).reset_index(drop=True)

        require(
            int(part["correct"].sum()) == EXPECTED_WASB[threshold],
            f"WASB {threshold}: correctness mismatch",
        )

        require(
            not (part["correct"] & ~part["oracle_correct"]).any(),
            "Selected detection not present in oracle pool",
        )

        if reference is None:
            reference = part
        else:
            align(reference, part)

        results[threshold] = part

    return results


def load_baselines(reference):
    raw = pd.read_csv(BASELINE).rename(
        columns={"frame": "annotation_frame"}
    )

    require(
        set(raw["method"]) == set(BASELINE_COUNTS),
        "Unexpected original baseline method names",
    )

    require(len(raw) == 2448, "Unexpected baseline frame count")

    results = {}

    for name, expected in BASELINE_COUNTS.items():
        part = raw[raw["method"].eq(name)].copy()

        stored_error = part["error_px"].copy()

        part = classify(part)
        scored = part["status"].eq("visible") & part["present"]

        require(
            np.allclose(
                stored_error[scored],
                part.loc[scored, "error_px"],
                atol=1e-6,
                rtol=0,
            ),
            f"{name}: stored error mismatch",
        )

        require(
            int(part["correct"].sum()) == expected,
            f"{name}: expected correctness mismatch",
        )

        _, part = align(reference, part)
        results[name] = part

    return results


def compare_baseline(w, b, threshold, method):
    w, b = align(w, b)

    pair = w[KEYS + TRUTH].copy()

    for suffix, part in [("w", w), ("b", b)]:
        for column in [
            "present", "correct", "state",
            "prediction_x", "prediction_y", "error_px",
        ]:
            pair[f"{column}_{suffix}"] = part[column]

    pair["wasb_threshold"] = threshold
    pair["baseline_method"] = method

    rows = []

    for rally, df in groups(pair):
        visible = df["status"].eq("visible")
        wc = df["correct_w"]
        bc = df["correct_b"]

        both = int((wc & bc).sum())
        w_only = int((wc & ~bc).sum())
        b_only = int((~wc & bc).sum())
        neither = int((visible & ~wc & ~bc).sum())

        n = int(visible.sum())

        require(
            both + w_only + b_only + neither == n,
            "Baseline overlap partition mismatch",
        )

        rows.append({
            "rally": rally,
            "wasb_threshold": threshold,
            "baseline_method": method,
            "visible": n,
            "both_correct": both,
            "wasb_only": w_only,
            "baseline_only": b_only,
            "neither_correct": neither,
            "baseline_recovers_missing": int(
                (bc & df["state_w"].eq("missing")).sum()
            ),
            "baseline_corrects_wrong": int(
                (bc & df["state_w"].eq("incorrect")).sum()
            ),
            "oracle_union_correct": int((wc | bc).sum()),
            "oracle_union_recall_pct": pct((wc | bc).sum(), n),
        })

    return rows, pair


def main():
    require(
        not OUT.exists() and not OUT.is_symlink(),
        f"Output already exists: {OUT}",
    )

    git_before = git_snapshot()

    verify(
        "configs/tracking_v1_frozen.json",
        "e170666084d1d6823427b2a4918edd8a032e707cca08e73a1fe7c248371e3fa2",
    )

    verify(
        "experiments/temporal_ball_v1/compare_detector_complementarity_v1.py",
        "23675bd493d259a83caf211c98bdc1e9474ba76b74a4339099ad3e3d888b2bf2",
    )

    verify(
        BASELINE,
        "4057ebce03ba3da9cd59bc891a578ddf829967a79711c7a37391647e0952166e",
    )

    verify(
        WASB,
        "4c1c341e73a49c2f2537fc1fb2f787e10c551a88a547bdff565ce29227536a30",
    )

    verify(PREVIOUS / "fingerprints.sha256")

    subprocess.run(
        ["shasum", "-a", "256", "-c", "fingerprints.sha256"],
        cwd=PREVIOUS,
        check=True,
    )

    manifest_path = PREVIOUS / "analysis_manifest.json"
    verify(manifest_path)

    manifest = json.loads(manifest_path.read_text())

    pair_path = PREVIOUS / "pairwise_frame_errors.csv"

    verify(
        pair_path,
        manifest["outputs"]["pairwise_frame_errors.csv"],
    )

    wasb = load_wasb()
    primary = wasb[0.30]

    require(
        primary["status"].value_counts().to_dict() == {
            "visible": 390,
            "uncertain": 14,
            "not_visible": 4,
        },
        "Visibility totals changed",
    )

    baselines = load_baselines(primary)

    print("\nAll original baseline correctness counts reproduced.")

    overlap_rows = []
    frame_tables = []

    for threshold in THRESHOLDS:
        for name, baseline in baselines.items():
            rows, frames = compare_baseline(
                wasb[threshold],
                baseline,
                threshold,
                name,
            )

            overlap_rows.extend(rows)
            frame_tables.append(frames)

    overlap = pd.DataFrame(overlap_rows)

    baseline_frames = pd.concat(
        frame_tables, ignore_index=True
    )

    require(len(overlap) == 90, "Baseline summary size mismatch")

    require(
        len(baseline_frames) == 12240,
        "Baseline frame table size mismatch",
    )

    # Retrospective failure analysis begins here.
    detail = primary[KEYS + TRUTH].copy()

    detail["wasb_primary_state"] = primary["state"]
    detail["wasb_primary_error_px"] = primary["error_px"]

    for threshold, frame in wasb.items():
        _, frame = align(primary, frame)

        tag = f"{threshold:.2f}".replace(".", "_")

        detail[f"correct_{tag}"] = frame["correct"]
        detail[f"oracle_{tag}"] = frame["oracle_correct"]
        detail[f"state_{tag}"] = frame["state"]
        detail[f"error_{tag}"] = frame["error_px"]

    for name, baseline in baselines.items():
        detail[f"{name}_correct"] = baseline["correct"]
        detail[f"{name}_state"] = baseline["state"]

    # Extract already evaluated TrackNetV2 comparison rows.
    pairs = pd.read_csv(pair_path)

    tracknet = pairs[
        pairs["wasb_threshold"].eq(0.30)
        & pairs["tracknet_threshold"].eq(0.50)
    ].copy()

    _, tracknet = align(primary, tracknet)

    detail["tracknet_0_50_correct"] = tracknet["correct_t"]
    detail["tracknet_0_50_state"] = tracknet["state_t"]

    detail["any_wasb_selected_correct"] = detail[
        [f"correct_{t:.2f}".replace(".", "_") for t in THRESHOLDS]
    ].any(axis=1)

    detail["any_wasb_candidate_correct"] = detail[
        [f"oracle_{t:.2f}".replace(".", "_") for t in THRESHOLDS]
    ].any(axis=1)

    detail["any_original_baseline_correct"] = detail[
        [f"{name}_correct" for name in BASELINE_COUNTS]
    ].any(axis=1)

    detail["failure_category"] = np.select(
        [
            detail["any_wasb_selected_correct"],
            detail["any_wasb_candidate_correct"],
        ],
        [
            "correct_selected_at_another_threshold",
            "correct_candidate_but_never_selected",
        ],
        default="no_correct_candidate_at_tested_thresholds",
    )

    failures = detail[
        detail["status"].eq("visible")
        & ~detail["correct_0_30"]
    ].copy()

    require(len(failures) == 78, "Primary failure count mismatch")

    summary_rows = []

    for rally, df in groups(detail):
        visible = df["status"].eq("visible")
        missed = visible & ~df["correct_0_30"]

        f = df.loc[missed]
        n = int(visible.sum())

        summary_rows.append({
            "rally": rally,
            "visible": n,
            "wasb_0_30_correct": int(df["correct_0_30"].sum()),
            "primary_failures": len(f),
            "primary_missing": int(
                f["wasb_primary_state"].eq("missing").sum()
            ),
            "primary_wrong": int(
                f["wasb_primary_state"].eq("incorrect").sum()
            ),
            "recoverable_selected_other_threshold": int(
                f["any_wasb_selected_correct"].sum()
            ),
            "recoverable_candidate_only": int(
                (
                    f["any_wasb_candidate_correct"]
                    & ~f["any_wasb_selected_correct"]
                ).sum()
            ),
            "no_correct_candidate_any_threshold": int(
                (~f["any_wasb_candidate_correct"]).sum()
            ),
            "any_original_baseline_recovers": int(
                f["any_original_baseline_correct"].sum()
            ),
            "tracknet_0_50_recovers": int(
                f["tracknet_0_50_correct"].sum()
            ),
            "any_threshold_selected_oracle_recall_pct": pct(
                df["any_wasb_selected_correct"].sum(), n
            ),
            "any_threshold_candidate_oracle_recall_pct": pct(
                df["any_wasb_candidate_correct"].sum(), n
            ),
        })

    failure_summary = pd.DataFrame(summary_rows)

    threshold_rows = []

    for rally, df in groups(failures):
        for threshold in THRESHOLDS:
            tag = f"{threshold:.2f}".replace(".", "_")

            threshold_rows.append({
                "rally": rally,
                "threshold": threshold,
                "primary_failures": len(df),
                "correct_selected": int(
                    df[f"correct_{tag}"].sum()
                ),
                "correct_candidate": int(
                    df[f"oracle_{tag}"].sum()
                ),
                "originally_missing_recovered": int(
                    (
                        df[f"correct_{tag}"]
                        & df["wasb_primary_state"].eq("missing")
                    ).sum()
                ),
                "originally_wrong_corrected": int(
                    (
                        df[f"correct_{tag}"]
                        & df["wasb_primary_state"].eq("incorrect")
                    ).sum()
                ),
            })

    threshold_summary = pd.DataFrame(threshold_rows)

    run_rows = []

    for rally, df in failures.groupby("rally", sort=True):
        df = df.sort_values("original_frame").copy()

        run_id = df["original_frame"].diff().ne(1).cumsum()

        for _, run in df.groupby(run_id):
            run_rows.append({
                "rally": rally,
                "start_original_frame": int(
                    run["original_frame"].min()
                ),
                "end_original_frame": int(
                    run["original_frame"].max()
                ),
                "length_frames": len(run),
                "recoverable_selected": int(
                    run["any_wasb_selected_correct"].sum()
                ),
                "recoverable_candidate": int(
                    run["any_wasb_candidate_correct"].sum()
                ),
                "no_correct_candidate": int(
                    (~run["any_wasb_candidate_correct"]).sum()
                ),
            })

    runs = pd.DataFrame(run_rows)

    require(
        runs["length_frames"].sum() == 78,
        "Failure run totals mismatch",
    )

    require(
        git_snapshot() == git_before,
        "Git changes unexpectedly modified",
    )

    OUT.mkdir(parents=False, exist_ok=False)

    tables = {
        "baseline_overlap.csv": overlap,
        "baseline_frame_comparison.csv": baseline_frames,
        "wasb_primary_failures.csv": failures,
        "wasb_failure_summary.csv": failure_summary,
        "wasb_threshold_recovery.csv": threshold_summary,
        "wasb_failure_runs.csv": runs,
    }

    for name, table in tables.items():
        table.to_csv(OUT / name, index=False)

    new_manifest = {
        "phase": "13.6E",
        "script_version": 2,
        "historical_methods": list(BASELINE_COUNTS),
        "experiment": OUT.name,
        "diagnostic_data_only": True,
        "inference_executed": False,
        "new_predictions_generated": False,
        "oracle_is_not_deployable": True,
        "production_threshold_selected": False,
        "tolerance_px": 10.0,
        "primary_wasb_threshold": 0.30,
        "source_fingerprints": INPUT_HASHES,
        "script_sha256": sha256(__file__),
        "git_diff_fingerprints_before": git_before,
        "git_diff_fingerprints_after": git_snapshot(),
        "outputs": {
            name: sha256(OUT / name) for name in tables
        },
    }

    with (OUT / "analysis_manifest.json").open("x") as f:
        json.dump(new_manifest, f, indent=2)

    with (OUT / "fingerprints.sha256").open("x") as f:
        for path in sorted(OUT.iterdir()):
            if path.name != "fingerprints.sha256":
                f.write(f"{sha256(path)}  {path.name}\n")

    print("\n=== ORIGINAL BASELINE COMPLEMENTARITY ===")

    print(
        overlap[
            overlap["rally"].eq("combined")
        ].round(3).to_string(index=False)
    )

    print("\n=== WASB 0.30 FAILURE SUMMARY ===")

    print(
        failure_summary.round(3).to_string(index=False)
    )

    print("\n=== RECOVERY FROM OTHER WASB THRESHOLDS ===")

    print(
        threshold_summary[
            threshold_summary["rally"].eq("combined")
        ].to_string(index=False)
    )

    print("\n=== LONGEST WASB FAILURE RUNS ===")

    print(
        runs.sort_values(
            "length_frames", ascending=False
        ).head(20).to_string(index=False)
    )

    print("\n=== TRACKNET-ONLY CORRECT FRAMES ===")

    print(
        failures.loc[
            failures["tracknet_0_50_correct"],
            KEYS + [
                "wasb_primary_state",
                "wasb_primary_error_px",
                "any_wasb_candidate_correct",
                "any_original_baseline_correct",
                "failure_category",
            ],
        ].to_string(index=False)
    )

    print("\n=== SAVED OUTPUTS ===")

    for name, table in tables.items():
        print(f"{name}: {len(table):,} rows")

    require(
        git_snapshot() == git_before,
        "Git diff fingerprint changed",
    )

    print("\nGit staged and unstaged fingerprints unchanged.")
    print("No inference performed.")
    print("No production threshold selected.")
    print(f"Results: {OUT}")

    print("\n=== PHASE 13.6E ANALYSIS COMPLETE ===")


if __name__ == "__main__":
    main()
