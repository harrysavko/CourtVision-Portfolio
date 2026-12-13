"""Phase 13.7D: retrospective raw WASB heatmap diagnostics.

Evaluation only. Never import into inference.
Uses existing probability heatmaps and verified evaluation data.
No models loaded, no new predictions, no modified observations.
"""

from pathlib import Path
import hashlib
import json
import subprocess
import os

import numpy as np
import pandas as pd


ROOT = Path("output/independent_validation")
BASE = ROOT / "wasb_full_evaluation_round_001"
OUT = ROOT / "wasb_heatmap_failure_round_001"

RADII = (5, 10, 20)
THRESHOLDS = (0.05, 0.10, 0.20, 0.30, 0.50)

WIDTH = 1728
HEIGHT = 1080

RALLIES = {
    "independent_001": {
        "start": 15,
        "end": 314,
        "raw_sha256":
            "a53041211f302241b42b92b37c27dee9714b16d32330fc77be02fe2ae800cefd",
    },
    "independent_002": {
        "start": 180,
        "end": 287,
        "raw_sha256":
            "7a32920956877cc23f951132971ec2b73e7ba78e3228c7b84cd93c00b75b6128",
    },
}

INPUT_HASHES = {}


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


def map_grid(affine, shape):
    """Map model pixel centers to original-image coordinates."""

    require(affine.shape == (2, 3), "Invalid affine shape")
    require(np.isfinite(affine).all(), "Invalid affine values")

    matrix = affine[:, :2]

    require(
        abs(np.linalg.det(matrix)) > 1e-12,
        "Singular affine",
    )

    yy, xx = np.indices(shape, dtype=np.float64)

    original_x = (
        affine[0, 0] * xx
        + affine[0, 1] * yy
        + affine[0, 2]
    )

    original_y = (
        affine[1, 0] * xx
        + affine[1, 1] * yy
        + affine[1, 2]
    )

    return original_x, original_y


def local_maxima(heatmap):
    """Eight-neighbor non-strict local maxima.

    Equal-valued plateau pixels may all qualify.
    This is a diagnostic feature, not a candidate decoder.
    """

    h, w = heatmap.shape

    padded = np.pad(
        heatmap,
        1,
        mode="constant",
        constant_values=-np.inf,
    )

    peaks = np.ones((h, w), dtype=bool)

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue

            neighbor = padded[
                1 + dy:1 + dy + h,
                1 + dx:1 + dx + w,
            ]

            peaks &= heatmap >= neighbor

    return peaks


def probability_band(value):
    if not np.isfinite(value):
        return "no_sampled_pixel"

    for threshold in reversed(THRESHOLDS):
        if value > threshold:
            return f"above_{threshold:.2f}"

    return "at_or_below_0.05"


def self_test():
    affine = np.array([
        [3.0, 0.0, 10.0],
        [0.0, 3.0, 20.0],
    ])

    x, y = map_grid(affine, (5, 5))

    require(x[2, 3] == 19.0, "Affine x test failed")
    require(y[2, 3] == 26.0, "Affine y test failed")

    heatmap = np.zeros((5, 5), dtype=np.float32)
    heatmap[2, 3] = 0.9

    peaks = local_maxima(heatmap)

    require(peaks[2, 3], "Peak test failed")
    require(not peaks[2, 2], "Non-peak test failed")

    require(
        probability_band(0.05) == "at_or_below_0.05",
        "Strict threshold boundary test failed",
    )

    require(
        probability_band(0.11) == "above_0.10",
        "Probability band test failed",
    )

    print("Synthetic affine and heatmap checks: PASS")


def load_evaluation():
    frame_path = BASE / "frame_errors.csv"

    verify(
        frame_path,
        "4c1c341e73a49c2f2537fc1fb2f787e10c551a88a547bdff565ce29227536a30",
    )

    frames = pd.read_csv(frame_path)

    keys = ["rally", "original_frame"]

    require(len(frames) == 2040, "Frame count mismatch")

    require(
        not frames.duplicated(keys + ["threshold"]).any(),
        "Duplicate evaluation keys",
    )

    require(
        set(frames["threshold"]) == set(THRESHOLDS),
        "Unexpected cached thresholds",
    )

    frames["candidate_correct_10"] = (
        frames["status"].eq("visible")
        & frames["minimum_candidate_error_px"].le(10)
    )

    pool = (
        frames.groupby(keys)["candidate_correct_10"]
        .any()
        .rename("any_correct_candidate")
        .reset_index()
    )

    base = frames[
        frames["threshold"].eq(0.30)
    ].copy()

    base = base.merge(
        pool,
        on=keys,
        validate="one_to_one",
    ).sort_values(keys).reset_index(drop=True)

    present = np.isfinite(
        base[["prediction_x", "prediction_y"]].to_numpy()
    ).all(axis=1)

    visible = base["status"].eq("visible")

    base["present"] = present

    base["correct_10"] = (
        visible & present
        & base["selected_error_px"].le(10)
    )

    base["category"] = np.select(
        [
            base["correct_10"],
            visible & ~base["correct_10"]
                & base["any_correct_candidate"],
            visible & ~base["any_correct_candidate"],
        ],
        [
            "correct_baseline",
            "failure_correct_candidate_available",
            "failure_no_correct_candidate",
        ],
        default="unscored_visibility",
    )

    require(len(base) == 408, "Baseline count mismatch")
    require(visible.sum() == 390, "Visible count mismatch")
    require(present.sum() == 325, "Observation count mismatch")
    require(base["correct_10"].sum() == 312,
            "Baseline correctness mismatch")

    require(
        base["any_correct_candidate"].sum() == 345,
        "Candidate oracle mismatch",
    )

    expected = {
        "correct_baseline": 312,
        "failure_correct_candidate_available": 33,
        "failure_no_correct_candidate": 45,
        "unscored_visibility": 18,
    }

    require(
        base["category"].value_counts().to_dict() == expected,
        "Failure classification mismatch",
    )

    return base


def analyze_frame(row, heatmap, affine):
    """Measure response around truth for evaluation only."""

    x, y = map_grid(affine, heatmap.shape)

    valid = (
        (x >= 0) & (x < WIDTH)
        & (y >= 0) & (y < HEIGHT)
    )

    require(valid.any(), "No valid image pixels")

    truth = np.array(
        [row.truth_x, row.truth_y],
        dtype=float,
    )

    require(
        np.isfinite(truth).all(),
        "Visible frame has invalid truth",
    )

    require(
        0 <= truth[0] < WIDTH
        and 0 <= truth[1] < HEIGHT,
        "Visible truth outside original image",
    )

    model_truth = np.linalg.solve(
        affine[:, :2],
        truth - affine[:, 2],
    )

    mx, my = model_truth

    h, w = heatmap.shape

    inside_sampled_extent = (
        0 <= mx <= w - 1
        and 0 <= my <= h - 1
    )

    distance = np.hypot(
        x - truth[0],
        y - truth[1],
    )

    global_index = np.unravel_index(
        np.argmax(heatmap),
        heatmap.shape,
    )

    valid_peak_index = np.unravel_index(
        np.argmax(np.where(valid, heatmap, -np.inf)),
        heatmap.shape,
    )

    global_peak = float(heatmap[global_index])
    valid_peak = float(heatmap[valid_peak_index])

    peaks = local_maxima(heatmap) & valid

    result = {
        "rally": row.rally,
        "original_frame": int(row.original_frame),
        "category": row.category,
        "baseline_present": bool(row.present),
        "baseline_error_px": row.selected_error_px,
        "any_correct_candidate": bool(
            row.any_correct_candidate
        ),
        "truth_x": float(truth[0]),
        "truth_y": float(truth[1]),
        "truth_model_x": float(mx),
        "truth_model_y": float(my),
        "truth_inside_sampled_extent": bool(
            inside_sampled_extent
        ),
        "nearest_valid_pixel_distance_px": float(
            distance[valid].min()
        ),
        "global_peak_probability": global_peak,
        "global_peak_valid": bool(valid[global_index]),
        "valid_global_peak_probability": valid_peak,
        "valid_global_peak_distance_px": float(
            distance[valid_peak_index]
        ),
        "valid_global_peak_x": float(x[valid_peak_index]),
        "valid_global_peak_y": float(y[valid_peak_index]),
    }

    for radius in RADII:
        region = valid & (distance <= radius)

        region_peaks = region & peaks

        values = heatmap[region]

        maximum = (
            float(values.max())
            if len(values) else np.nan
        )

        result[f"pixels_within_{radius}px"] = int(
            region.sum()
        )

        result[f"max_probability_{radius}px"] = maximum

        result[f"local_maxima_within_{radius}px"] = int(
            region_peaks.sum()
        )

        result[f"strongest_local_maximum_{radius}px"] = (
            float(heatmap[region_peaks].max())
            if region_peaks.any() else np.nan
        )

        for threshold in THRESHOLDS:
            tag = str(threshold).replace(".", "_")

            result[
                f"pixels_above_{tag}_within_{radius}px"
            ] = int((values > threshold).sum())

    near_peak = result["max_probability_10px"]

    result["local_to_global_ratio_10px"] = (
        near_peak / valid_peak
        if np.isfinite(near_peak) and valid_peak > 0
        else np.nan
    )

    result["probability_band_10px"] = probability_band(
        near_peak
    )

    return result


def summarize(detail):
    rows = []

    groups = list(detail.groupby("rally"))
    groups.append(("combined", detail))

    for rally, part in groups:
        for category, group in part.groupby("category"):
            n = len(group)

            row = {
                "rally": rally,
                "category": category,
                "frames": n,
                "truth_outside_sampled_extent": int(
                    (~group[
                        "truth_inside_sampled_extent"
                    ]).sum()
                ),
                "no_valid_pixel_within_10px": int(
                    group[
                        "pixels_within_10px"
                    ].eq(0).sum()
                ),
                "median_local_to_global_ratio": group[
                    "local_to_global_ratio_10px"
                ].median(),
                "median_global_peak_distance_px": group[
                    "valid_global_peak_distance_px"
                ].median(),
            }

            for radius in RADII:
                values = group[
                    f"max_probability_{radius}px"
                ]

                row[
                    f"median_probability_{radius}px"
                ] = values.median()

                row[
                    f"global_peak_within_{radius}px"
                ] = int(
                    group[
                        "valid_global_peak_distance_px"
                    ].le(radius).sum()
                )

                for threshold in THRESHOLDS:
                    tag = str(threshold).replace(".", "_")

                    row[
                        f"response_above_{tag}_{radius}px"
                    ] = int(values.gt(threshold).sum())

            rows.append(row)

    return pd.DataFrame(rows)


def main():
    require(
        not OUT.exists() and not OUT.is_symlink(),
        f"Output already exists: {OUT}",
    )

    git_before = git_snapshot()
    script_hash = sha256(__file__)

    print("Frozen script SHA-256:", script_hash)

    verify(
        "configs/tracking_v1_frozen.json",
        "e170666084d1d6823427b2a4918edd8a032e707cca08e73a1fe7c248371e3fa2",
    )

    verify(
        "experiments/temporal_ball_v1/diagnose_wasb_localization_v1.py",
        "9a7e02b4afe6ca30661e9836e17ee029a1d531fab1dd90a8310d6fd9d6451141",
    )

    self_test()

    base = load_evaluation()

    print("Baseline and oracle counts reproduced.")

    rows = []

    for rally, config in RALLIES.items():
        directory = ROOT / f"wasb_{rally}_round_001"
        path = directory / "raw_heatmaps.npz"

        print(f"\nVerifying raw cache: {rally}")

        verify(path, config["raw_sha256"])

        expected_frames = np.arange(
            config["start"],
            config["end"] + 1,
        )

        # Load probabilities and coordinate transforms only.
        # Raw logits are not needed for this diagnosis.
        with np.load(path, allow_pickle=False) as cache:
            indices = cache["frame_indices"]
            probabilities = cache["probabilities"]
            affines = cache["inverse_affines"]

        n = len(expected_frames)

        require(
            np.array_equal(indices, expected_frames),
            f"{rally}: frame index mismatch",
        )

        require(
            probabilities.shape == (n, 288, 512),
            f"{rally}: heatmap shape mismatch",
        )

        require(
            probabilities.dtype == np.float32,
            f"{rally}: heatmap dtype mismatch",
        )

        require(
            affines.shape == (n, 2, 3),
            f"{rally}: affine shape mismatch",
        )

        require(
            np.isfinite(probabilities).all(),
            f"{rally}: nonfinite probabilities",
        )

        require(
            probabilities.min() >= 0
            and probabilities.max() <= 1,
            f"{rally}: probability range mismatch",
        )

        require(
            np.isfinite(affines).all(),
            f"{rally}: nonfinite affines",
        )

        subset = base[base["rally"].eq(rally)]

        require(
            np.array_equal(
                subset["original_frame"],
                expected_frames,
            ),
            f"{rally}: evaluation alignment mismatch",
        )

        for row in subset.itertuples(index=False):
            if row.status != "visible":
                continue

            i = int(row.original_frame - config["start"])

            rows.append(analyze_frame(
                row,
                probabilities[i],
                affines[i],
            ))

        print(
            f"{rally}: analyzed "
            f"{subset['status'].eq('visible').sum()} "
            "visible frames"
        )

        del probabilities, affines, indices

    detail = pd.DataFrame(rows)

    require(len(detail) == 390, "Diagnostic row count mismatch")

    require(
        not detail.duplicated(
            ["rally", "original_frame"]
        ).any(),
        "Duplicate diagnostic frame keys",
    )

    unresolved = detail[
        detail["category"].eq(
            "failure_no_correct_candidate"
        )
    ].copy()

    require(len(unresolved) == 45,
            "Unresolved frame count mismatch")

    summary = summarize(detail)

    bands = (
        detail.groupby(
            ["category", "probability_band_10px"]
        )
        .size()
        .rename("frames")
        .reset_index()
    )

    # Summarize consecutive unresolved runs.
    runs = []

    for rally, group in unresolved.groupby("rally"):
        group = group.sort_values("original_frame").copy()

        run_ids = (
            group["original_frame"].diff().ne(1).cumsum()
        )

        for _, run in group.groupby(run_ids):
            runs.append({
                "rally": rally,
                "start_frame": int(
                    run["original_frame"].min()
                ),
                "end_frame": int(
                    run["original_frame"].max()
                ),
                "length_frames": len(run),
                "local_response_above_0_05": int(
                    run[
                        "max_probability_10px"
                    ].gt(0.05).sum()
                ),
                "median_local_probability": run[
                    "max_probability_10px"
                ].median(),
            })

    runs = pd.DataFrame(runs)

    require(
        runs["length_frames"].sum() == 45,
        "Unresolved run count mismatch",
    )

    require(
        git_snapshot() == git_before,
        "Git diff fingerprint changed",
    )

    require(
        sha256(__file__) == script_hash,
        "Diagnostic script changed",
    )

    # Recheck inputs before saving.
    for path, digest in INPUT_HASHES.items():
        require(
            sha256(path) == digest,
            f"Input changed during analysis: {path}",
        )

    OUT.mkdir(parents=False, exist_ok=False)

    tables = {
        "frame_heatmap_diagnostics.csv": detail,
        "heatmap_summary.csv": summary,
        "probability_bands.csv": bands,
        "unresolved_frames.csv": unresolved,
        "unresolved_runs.csv": runs,
    }

    for name, table in tables.items():
        with (OUT / name).open("x") as f:
            table.to_csv(f, index=False)

    manifest = {
        "phase": "13.7D",
        "diagnostic_data_only": True,
        "inference_executed": False,
        "new_predictions_generated": False,
        "ground_truth_used_only_for_diagnosis": True,
        "production_promotion": False,
        "radii_original_pixels": RADII,
        "probability_thresholds": THRESHOLDS,
        "strict_threshold_comparison": True,
        "local_maxima_allow_plateaus": True,
        "heatmap_peak_is_not_calibrated_confidence": True,
        "raw_pixel_response_is_not_candidate_correctness": True,
        "source_fingerprints": INPUT_HASHES,
        "script_sha256": script_hash,
        "git_diff_fingerprints_before": git_before,
        "git_diff_fingerprints_after": git_snapshot(),
        "outputs": {
            name: sha256(OUT / name)
            for name in tables
        },
    }

    with (OUT / "diagnostic_manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)

    with (OUT / "fingerprints.sha256").open("x") as f:
        for path in sorted(OUT.iterdir()):
            if path.name != "fingerprints.sha256":
                f.write(
                    f"{sha256(path)}  {path.name}\n"
                )

    print("\n=== COMBINED HEATMAP RESPONSE SUMMARY ===")

    combined = summary[
        summary["rally"].eq("combined")
    ]

    columns = [
        "category",
        "frames",
        "truth_outside_sampled_extent",
        "no_valid_pixel_within_10px",
        "median_probability_5px",
        "median_probability_10px",
        "median_probability_20px",
        "median_local_to_global_ratio",
        "global_peak_within_10px",
        "median_global_peak_distance_px",
    ]

    print(
        combined[columns].round(5).to_string(index=False)
    )

    print("\n=== LOCAL RESPONSE ABOVE EACH THRESHOLD ===")

    columns = ["category", "frames"] + [
        f"response_above_{str(t).replace('.', '_')}_10px"
        for t in THRESHOLDS
    ]

    print(combined[columns].to_string(index=False))

    print("\n=== PROBABILITY BAND COUNTS ===")
    print(bands.to_string(index=False))

    print("\n=== 45 UNRESOLVED FRAMES ===")

    print(unresolved[[
        "rally",
        "original_frame",
        "truth_inside_sampled_extent",
        "max_probability_10px",
        "strongest_local_maximum_10px",
        "max_probability_20px",
        "valid_global_peak_probability",
        "valid_global_peak_distance_px",
        "local_to_global_ratio_10px",
    ]].round(5).to_string(index=False))

    print("\n=== LONGEST UNRESOLVED RUNS ===")

    print(
        runs.sort_values(
            "length_frames", ascending=False
        ).head(15).round(5).to_string(index=False)
    )

    print("\n=== SAVED OUTPUTS ===")

    for name, table in tables.items():
        print(f"{name}: {len(table)} rows")

    require(
        git_snapshot() == git_before,
        "Git diff fingerprint changed",
    )

    print("\nAll input fingerprints preserved.")
    print("No models loaded.")
    print("No new predictions generated.")
    print("No neural inference performed.")
    print("Git diff fingerprints unchanged.")
    print(f"Results: {OUT}")
    print("\n=== PHASE 13.7D COMPLETE ===")


if __name__ == "__main__":
    main()
