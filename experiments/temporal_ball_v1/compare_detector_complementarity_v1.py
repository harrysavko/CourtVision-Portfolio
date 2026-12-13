"""Phase 13.6: retrospective cached-detector comparison.

Evaluation only. Never import this script into inference.
No neural inference, model loading, or new predictions.
"""

from pathlib import Path
from itertools import product
import hashlib
import json
import subprocess
import os

import numpy as np
import pandas as pd


ROOT = Path("output/independent_validation")
OUT = ROOT / "detector_complementarity_round_001"

THRESHOLDS = (0.05, 0.10, 0.20, 0.30, 0.50)
TOLERANCE = 10.0
AGREEMENT_DISTANCES = (5.0, 10.0, 20.0)
HIGH_PEAK = 0.50

KEYS = ["rally", "original_frame"]

TRUTH = [
    "annotation_frame",
    "status",
    "truth_x",
    "truth_y",
]

MODELS = {
    "wasb": ROOT / "wasb_full_evaluation_round_001",
    "tracknetv2": ROOT / "tracknetv2_full_evaluation_round_001",
}

EXPECTED_RALLIES = {
    "independent_001": (15, 314),
    "independent_002": (180, 287),
}

EXPECTED_STATUS = {
    "visible": 390,
    "uncertain": 14,
    "not_visible": 4,
}

EXPECTED_CORRECT = {
    "wasb": [325, 328, 320, 312, 302],
    "tracknetv2": [279, 275, 272, 270, 267],
}

EXPECTED_CANDIDATES = {
    "wasb": 3923,
    "tracknetv2": 1497,
}

EXPECTED_FRAME_HASHES = {
    "wasb":
        "4c1c341e73a49c2f2537fc1fb2f787e10c551a88a547bdff565ce29227536a30",
    "tracknetv2":
        "b75da4e3e5417f2ea3fc06eb16ea5a92962f52470807a177d727cb83dfa56fbc",
}

EXPECTED_ANNOTATIONS = {
    "independent_001":
        "432121ca22a20d7b106165591d8e9bb4eca6f2e92b4e92b1fc2adba7206545e2",
    "independent_002":
        "680fec75d0326ef7ff1458b18878ee9e53d5ef23ff2d5e6c1799f81be2816b78",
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
    actual = sha256(path)

    if expected is not None:
        require(actual == expected, f"Hash mismatch: {path}")

    INPUT_HASHES[str(path)] = actual
    return actual


def git_snapshot():
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")

    result = {}

    for label, args in {
        "staged": ["git", "diff", "--cached", "--binary"],
        "unstaged": ["git", "diff", "--binary"],
    }.items():
        data = subprocess.check_output(args, env=env)
        result[label] = hashlib.sha256(data).hexdigest()

    return result


def pct(n, d):
    return 100.0 * n / d if d else np.nan


def groups(df):
    for rally, part in df.groupby("rally", sort=True):
        yield rally, part

    yield "combined", df


def load_detector(model):
    directory = MODELS[model]
    manifest_path = directory / "evaluation_manifest.json"

    verify(manifest_path)
    manifest = json.loads(manifest_path.read_text())

    require(
        manifest["diagnostic_data"] is True,
        f"{model}: expected diagnostic data",
    )
    require(
        manifest["ground_truth_used_for_inference"] is False,
        f"{model}: inference provenance mismatch",
    )
    require(
        manifest["original_metrics_sha256"]
        == INPUT_HASHES["scripts/evaluate_independent.py"],
        f"{model}: metric implementation mismatch",
    )

    for rally, expected in EXPECTED_ANNOTATIONS.items():
        path = ROOT / rally / "annotations.csv"

        require(
            manifest["source_fingerprints"][str(path)] == expected,
            f"{model}: annotation provenance mismatch",
        )

    for name, digest in manifest["outputs"].items():
        verify(directory / name, digest)

    frames_path = directory / "frame_errors.csv"

    verify(frames_path, EXPECTED_FRAME_HASHES[model])

    frames = pd.read_csv(frames_path)
    candidates = pd.read_csv(directory / "candidate_errors.csv")

    require(len(frames) == 2040, f"{model}: frame count mismatch")
    require(
        len(candidates) == EXPECTED_CANDIDATES[model],
        f"{model}: candidate count mismatch",
    )

    require(
        set(frames["threshold"]) == set(THRESHOLDS),
        f"{model}: unexpected thresholds",
    )

    full_keys = ["threshold", *KEYS]

    require(
        not frames.duplicated(full_keys).any(),
        f"{model}: duplicate frame keys",
    )

    candidates = candidates.rename(
        columns={"frame": "original_frame"}
    )

    require(
        not candidates.duplicated(
            full_keys + ["candidate_rank"]
        ).any(),
        f"{model}: duplicate candidate ranks",
    )

    selected = candidates[
        candidates["candidate_rank"].eq(1)
    ].copy()

    require(
        selected["selected"].astype(str).str.lower().eq("true").all(),
        f"{model}: rank-one selection mismatch",
    )

    peaks = selected[
        full_keys + ["peak_probability", "heatmap_mass", "x", "y"]
    ].rename(columns={"x": "candidate_x", "y": "candidate_y"})

    frames = frames.merge(
        peaks,
        on=full_keys,
        how="left",
        validate="one_to_one",
    )

    candidate_stats = (
        candidates.groupby(full_keys)
        .agg(
            actual_candidate_count=("candidate_rank", "size"),
            actual_minimum_error=("error_px", "min"),
        )
        .reset_index()
    )

    frames = frames.merge(
        candidate_stats,
        on=full_keys,
        how="left",
        validate="one_to_one",
    )

    require(
        frames["actual_candidate_count"]
        .fillna(0)
        .eq(frames["candidate_count"])
        .all(),
        f"{model}: candidate counts disagree",
    )

    present = np.isfinite(
        frames[["prediction_x", "prediction_y"]].to_numpy()
    ).all(axis=1)

    visible = frames["status"].eq("visible")
    uncertain = frames["status"].eq("uncertain")
    invisible = frames["status"].eq("not_visible")

    require(
        np.array_equal(
            present,
            frames["candidate_count"].gt(0).to_numpy(),
        ),
        f"{model}: inconsistent prediction presence",
    )

    require(
        np.allclose(
            frames[["prediction_x", "prediction_y"]],
            frames[["candidate_x", "candidate_y"]],
            equal_nan=True,
            atol=1e-7,
            rtol=0,
        ),
        f"{model}: selected candidate coordinates mismatch",
    )

    recalculated_error = np.hypot(
        frames["prediction_x"] - frames["truth_x"],
        frames["prediction_y"] - frames["truth_y"],
    )

    scored = visible & present

    require(
        np.isfinite(recalculated_error[scored]).all(),
        f"{model}: invalid visible-frame errors",
    )

    require(
        np.allclose(
            recalculated_error[scored],
            frames.loc[scored, "selected_error_px"],
            atol=1e-6,
            rtol=0,
        ),
        f"{model}: selected error mismatch",
    )

    require(
        np.allclose(
            frames.loc[visible, "minimum_candidate_error_px"],
            frames.loc[visible, "actual_minimum_error"],
            equal_nan=True,
            atol=1e-6,
            rtol=0,
        ),
        f"{model}: candidate minimum errors mismatch",
    )

    frames["present"] = present

    frames["correct"] = (
        visible & present
        & frames["selected_error_px"].le(TOLERANCE)
    )

    frames["oracle_correct"] = (
        visible
        & frames["minimum_candidate_error_px"].le(TOLERANCE)
    )

    require(
        not (frames["correct"] & ~frames["oracle_correct"]).any(),
        f"{model}: selected correctness exceeds oracle correctness",
    )

    frames["state"] = np.select(
        [
            frames["correct"],
            visible & present & ~frames["correct"],
            visible & ~present,
            uncertain & present,
            uncertain & ~present,
            invisible & present,
            invisible & ~present,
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
        not frames["state"].eq("invalid").any(),
        f"{model}: unexpected annotation state",
    )

    reference = None

    for threshold, expected_correct in zip(
        THRESHOLDS, EXPECTED_CORRECT[model]
    ):
        part = frames.loc[
            frames["threshold"].eq(threshold)
        ].sort_values(KEYS).reset_index(drop=True)

        require(len(part) == 408, f"{model}: incomplete threshold")
        require(
            part["status"].value_counts().to_dict() == EXPECTED_STATUS,
            f"{model}: visibility mismatch",
        )
        require(
            part["correct"].sum() == expected_correct,
            f"{model}: previous benchmark correctness mismatch",
        )

        for rally, (start, end) in EXPECTED_RALLIES.items():
            local = part[part["rally"].eq(rally)]

            require(
                np.array_equal(
                    local["original_frame"],
                    np.arange(start, end + 1),
                ),
                f"{model}: original frame alignment mismatch",
            )

            require(
                np.array_equal(
                    local["annotation_frame"],
                    np.arange(end - start + 1),
                ),
                f"{model}: annotation frame alignment mismatch",
            )

        current = part[KEYS + TRUTH]

        if reference is None:
            reference = current
        else:
            pd.testing.assert_frame_equal(reference, current)

    return frames


def pair_frames(wasb, tracknet, wt, tt):
    left = wasb[wasb["threshold"].eq(wt)].copy()
    right = tracknet[tracknet["threshold"].eq(tt)].copy()

    fields = [
        "prediction_x",
        "prediction_y",
        "selected_error_px",
        "minimum_candidate_error_px",
        "candidate_count",
        "peak_probability",
        "heatmap_mass",
        "present",
        "correct",
        "oracle_correct",
        "state",
    ]

    pair = left[KEYS + TRUTH + fields].merge(
        right[KEYS + TRUTH + fields],
        on=KEYS,
        suffixes=("_w", "_t"),
        validate="one_to_one",
    )

    require(len(pair) == 408, "Incomplete detector join")

    for column in TRUTH:
        pd.testing.assert_series_equal(
            pair[f"{column}_w"],
            pair[f"{column}_t"],
            check_names=False,
        )

        pair[column] = pair[f"{column}_w"]
        pair = pair.drop(
            columns=[f"{column}_w", f"{column}_t"]
        )

    pair["wasb_threshold"] = wt
    pair["tracknet_threshold"] = tt

    pair["disagreement_px"] = np.hypot(
        pair["prediction_x_w"] - pair["prediction_x_t"],
        pair["prediction_y_w"] - pair["prediction_y_t"],
    )

    visible = pair["status"].eq("visible")

    pair["correctness_overlap"] = np.select(
        [
            visible & pair["correct_w"] & pair["correct_t"],
            visible & pair["correct_w"] & ~pair["correct_t"],
            visible & ~pair["correct_w"] & pair["correct_t"],
            visible & ~pair["correct_w"] & ~pair["correct_t"],
        ],
        ["both_correct", "wasb_only", "tracknet_only", "neither"],
        default="unscored_visibility",
    )

    return pair.sort_values(KEYS).reset_index(drop=True)


def summarize_pair(df, rally, wt, tt):
    visible = df["status"].eq("visible")
    uncertain = df["status"].eq("uncertain")
    invisible = df["status"].eq("not_visible")

    w = df["correct_w"]
    t = df["correct_t"]

    both = int((w & t).sum())
    w_only = int((w & ~t).sum())
    t_only = int((~w & t).sum())
    neither = int((visible & ~w & ~t).sum())

    union = both + w_only + t_only
    n = int(visible.sum())

    recovered_missing = int(
        (t & df["state_w"].eq("missing")).sum()
    )

    recovered_wrong = int(
        (t & df["state_w"].eq("incorrect")).sum()
    )

    require(both + w_only + t_only + neither == n,
            "Overlap partition mismatch")

    require(recovered_missing + recovered_wrong == t_only,
            "TrackNet-only partition mismatch")

    disagreements = df["disagreement_px"].dropna()

    candidate_union = (
        df["oracle_correct_w"] | df["oracle_correct_t"]
    )

    return {
        "rally": rally,
        "wasb_threshold": wt,
        "tracknet_threshold": tt,
        "visible": n,
        "both_correct": both,
        "wasb_only": w_only,
        "tracknet_only": t_only,
        "neither_correct": neither,
        "tracknet_recovers_wasb_missing": recovered_missing,
        "tracknet_corrects_wasb_wrong": recovered_wrong,
        "both_missing_visible": int(
            (visible & ~df["present_w"] & ~df["present_t"]).sum()
        ),
        "both_wrong_visible": int(
            (df["state_w"].eq("incorrect")
             & df["state_t"].eq("incorrect")).sum()
        ),
        "selected_union_correct": union,
        "selected_union_recall_pct": pct(union, n),
        "candidate_union_correct": int(candidate_union.sum()),
        "candidate_union_recall_pct": pct(candidate_union.sum(), n),
        "wasb_recall_pct": pct(w.sum(), n),
        "tracknet_recall_pct": pct(t.sum(), n),
        "tracknet_gain_over_wasb_pp": pct(t_only, n),
        "neither_candidate_correct": int(
            (visible & ~candidate_union).sum()
        ),
        "wasb_not_visible_predictions": int(
            (invisible & df["present_w"]).sum()
        ),
        "tracknet_not_visible_predictions": int(
            (invisible & df["present_t"]).sum()
        ),
        "wasb_uncertain_predictions": int(
            (uncertain & df["present_w"]).sum()
        ),
        "tracknet_uncertain_predictions": int(
            (uncertain & df["present_t"]).sum()
        ),
        "both_present": len(disagreements),
        "median_disagreement_px": disagreements.median(),
        "p95_disagreement_px": disagreements.quantile(0.95),
        "max_disagreement_px": disagreements.max(),
    }


def agreement_summary(df, rally, wt, tt):
    rows = []

    for distance, high_peak in product(
        AGREEMENT_DISTANCES, (False, True)
    ):
        accepted = (
            df["present_w"] & df["present_t"]
            & df["disagreement_px"].le(distance)
        )

        if high_peak:
            accepted &= (
                df["peak_probability_w"].ge(HIGH_PEAK)
                & df["peak_probability_t"].ge(HIGH_PEAK)
            )

        visible = df["status"].eq("visible")
        invisible = df["status"].eq("not_visible")
        uncertain = df["status"].eq("uncertain")

        confirmed = accepted & (visible | invisible)
        n = int(confirmed.sum())

        both_correct = int(
            (accepted & df["correct_w"] & df["correct_t"]).sum()
        )

        rows.append({
            "rally": rally,
            "wasb_threshold": wt,
            "tracknet_threshold": tt,
            "agreement_distance_px": distance,
            "require_both_peaks_ge_0_50": high_peak,
            "accepted_frames": int(accepted.sum()),
            "confirmed_frames": n,
            "both_correct": both_correct,
            "both_correct_confirmed_pct": pct(both_correct, n),
            "wasb_confirmed_precision_pct": pct(
                (accepted & df["correct_w"]).sum(), n
            ),
            "tracknet_confirmed_precision_pct": pct(
                (accepted & df["correct_t"]).sum(), n
            ),
            "accepted_not_visible": int(
                (accepted & invisible).sum()
            ),
            "accepted_uncertain": int(
                (accepted & uncertain).sum()
            ),
        })

    return rows


def failure_runs(pair, wt, tt):
    rows = []

    for rally, group in pair.groupby("rally", sort=True):
        group = group.sort_values("original_frame")
        visible = group["status"].eq("visible")

        masks = {
            "wasb_missing": group["state_w"].eq("missing"),
            "wasb_wrong": group["state_w"].eq("incorrect"),
            "wasb_failure": visible & ~group["correct_w"],
            "tracknet_failure": visible & ~group["correct_t"],
            "both_missing": (
                visible & ~group["present_w"] & ~group["present_t"]
            ),
            "joint_failure": (
                visible & ~group["correct_w"] & ~group["correct_t"]
            ),
            "joint_candidate_failure": (
                visible
                & ~group["oracle_correct_w"]
                & ~group["oracle_correct_t"]
            ),
            "tracknet_only": (
                visible & ~group["correct_w"] & group["correct_t"]
            ),
        }

        for kind, mask in masks.items():
            indices = group.loc[mask, "original_frame"].to_numpy()

            if len(indices) == 0:
                continue

            split_at = np.flatnonzero(np.diff(indices) != 1) + 1

            for run in np.split(indices, split_at):
                rows.append({
                    "rally": rally,
                    "wasb_threshold": wt,
                    "tracknet_threshold": tt,
                    "run_type": kind,
                    "start_original_frame": int(run[0]),
                    "end_original_frame": int(run[-1]),
                    "length_frames": len(run),
                })

    return rows


def main():
    require(not OUT.exists() and not OUT.is_symlink(),
            f"Output already exists: {OUT}")

    git_before = git_snapshot()

    verify(
        "configs/tracking_v1_frozen.json",
        "e170666084d1d6823427b2a4918edd8a032e707cca08e73a1fe7c248371e3fa2",
    )

    verify(
        "scripts/evaluate_independent.py",
        "47131498a269da1c4a30a4d8e5400576b8ff7469522e3b1b50da072c9aeb3170",
    )

    for rally, expected in EXPECTED_ANNOTATIONS.items():
        verify(ROOT / rally / "annotations.csv", expected)

    print("Loading verified cached evaluation data...")

    wasb = load_detector("wasb")
    tracknet = load_detector("tracknetv2")

    print("Both detector benchmarks reproduced at 10 px.")

    overlap_rows = []
    agreement_rows = []
    run_rows = []
    frame_tables = []
    state_tables = []

    for wt, tt in product(THRESHOLDS, repeat=2):
        pair = pair_frames(wasb, tracknet, wt, tt)
        frame_tables.append(pair)

        for rally, group in groups(pair):
            overlap_rows.append(
                summarize_pair(group, rally, wt, tt)
            )

            agreement_rows.extend(
                agreement_summary(group, rally, wt, tt)
            )

            states = (
                group.groupby(["status", "state_w", "state_t"])
                .size()
                .rename("frames")
                .reset_index()
            )

            states["rally"] = rally
            states["wasb_threshold"] = wt
            states["tracknet_threshold"] = tt

            state_tables.append(states)

        run_rows.extend(failure_runs(pair, wt, tt))

    overlap = pd.DataFrame(overlap_rows)
    agreement = pd.DataFrame(agreement_rows)
    runs = pd.DataFrame(run_rows)
    frames = pd.concat(frame_tables, ignore_index=True)
    states = pd.concat(state_tables, ignore_index=True)

    require(len(overlap) == 75, "Unexpected overlap summary size")
    require(len(frames) == 10200, "Unexpected pair-frame count")
    require(len(agreement) == 450, "Unexpected agreement count")

    baseline_path = ROOT / "evaluation_v1/frame_errors.csv"

    verify(
        baseline_path,
        "4057ebce03ba3da9cd59bc891a578ddf829967a79711c7a37391647e0952166e",
    )

    baseline_preview = pd.read_csv(baseline_path, nrows=3)

    benchmark = pd.read_csv(
        MODELS["tracknetv2"] / "detector_comparison.csv"
    )

    require(len(benchmark) == 39,
            "Unexpected benchmark table size")

    require(git_snapshot() == git_before,
            "Git changes unexpectedly modified")

    # No output directory is created until validation succeeds.
    OUT.mkdir(parents=False, exist_ok=False)

    tables = {
        "pairwise_overlap.csv": overlap,
        "pairwise_frame_errors.csv": frames,
        "agreement_summary.csv": agreement,
        "failure_runs.csv": runs,
        "state_contingency.csv": states,
        "existing_detector_comparison.csv": benchmark,
    }

    for name, table in tables.items():
        table.to_csv(OUT / name, index=False)

    manifest = {
        "phase": "13.6",
        "experiment": OUT.name,
        "diagnostic_data_only": True,
        "inference_executed": False,
        "new_predictions_generated": False,
        "production_threshold_selected": False,
        "oracle_is_not_deployable": True,
        "tolerance_px": TOLERANCE,
        "thresholds": THRESHOLDS,
        "agreement_distances_px": AGREEMENT_DISTANCES,
        "high_peak_cutoff": HIGH_PEAK,
        "high_peak_is_not_calibrated_confidence": True,
        "source_fingerprints": INPUT_HASHES,
        "script_sha256": sha256(__file__),
        "git_diff_fingerprints_before": git_before,
        "git_diff_fingerprints_after": git_snapshot(),
        "outputs": {
            name: sha256(OUT / name) for name in tables
        },
        "baseline_frame_overlap_pending": True,
        "baseline_frame_columns": list(baseline_preview.columns),
    }

    with (OUT / "analysis_manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)

    with (OUT / "fingerprints.sha256").open("x") as f:
        for path in sorted(OUT.iterdir()):
            if path.name != "fingerprints.sha256":
                f.write(f"{sha256(path)}  {path.name}\n")

    print("\n=== COMBINED SELECTED-DETECTOR OVERLAP ===")

    columns = [
        "wasb_threshold",
        "tracknet_threshold",
        "both_correct",
        "wasb_only",
        "tracknet_only",
        "neither_correct",
        "tracknet_recovers_wasb_missing",
        "tracknet_corrects_wasb_wrong",
        "selected_union_recall_pct",
        "candidate_union_recall_pct",
    ]

    combined = overlap[overlap["rally"].eq("combined")]

    print(combined[columns].round(3).to_string(index=False))

    print("\n=== PRIMARY COMPARISON BY RALLY ===")

    primary = overlap[
        overlap["wasb_threshold"].eq(0.30)
        & overlap["tracknet_threshold"].eq(0.50)
    ]

    print(primary[["rally"] + columns].round(3).to_string(index=False))

    print("\n=== PRIMARY COMPARISON: AGREEMENT ===")

    primary_agreement = agreement[
        agreement["rally"].eq("combined")
        & agreement["wasb_threshold"].eq(0.30)
        & agreement["tracknet_threshold"].eq(0.50)
    ]

    print(primary_agreement.round(3).to_string(index=False))

    print("\n=== LONGEST PRIMARY JOINT FAILURE RUNS ===")

    primary_runs = runs[
        runs["wasb_threshold"].eq(0.30)
        & runs["tracknet_threshold"].eq(0.50)
        & runs["run_type"].eq("joint_failure")
    ]

    print(
        primary_runs.sort_values(
            "length_frames", ascending=False
        ).head(15).to_string(index=False)
    )

    print("\n=== ORIGINAL BASELINE FRAME SCHEMA ===")
    print(list(baseline_preview.columns))
    print(baseline_preview.to_string(index=False))

    print("\n=== SAVED OUTPUTS ===")
    for name, table in tables.items():
        print(f"{name}: {len(table):,} rows")

    require(git_snapshot() == git_before,
            "Git diff fingerprint changed")

    print("\nGit staged and unstaged diff fingerprints unchanged.")
    print("No models loaded. No inference performed.")
    print("No production threshold selected.")
    print(f"Results: {OUT}")
    print("\n=== COMPLEMENTARITY ANALYSIS COMPLETE ===")


if __name__ == "__main__":
    main()
