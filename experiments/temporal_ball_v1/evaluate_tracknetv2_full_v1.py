"""Phase 13.5D.2: evaluate fingerprinted full-rally TrackNetV2 predictions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.evaluate_independent import metrics, sha, require

from .evaluate_smoke_v1 import verify_fingerprints


ROOT = Path("output/independent_validation")
OUTPUT = ROOT / "tracknetv2_full_evaluation_round_001"
REGISTRY = ROOT / "footage_manifest.json"
FROZEN = Path("configs/tracking_v1_frozen.json")

THRESHOLDS = [0.05, 0.10, 0.20, 0.30, 0.50]

FROZEN_HASH = (
    "e170666084d1d6823427b2a4918edd8a0"
    "32e707cca08e73a1fe7c248371e3fa2"
)

CASES = {
    "independent_001": {
        "start": 15,
        "end": 314,
        "visible": 293,
        "uncertain": 7,
        "not_visible": 0,
        "video_hash":
            "57a22cb2de9864c622bf37dde4ea1338385d53b154d43be47d49efc553a0e15b",
        "cache_hash":
            "4667980fdb02437174fdf50de950d51a2aef05ca85cc5ec0157a26a04a2615a0",
    },
    "independent_002": {
        "start": 180,
        "end": 287,
        "visible": 97,
        "uncertain": 7,
        "not_visible": 4,
        "video_hash":
            "afb2ded4d985b3de9e1759a011792be760ae30439c56415b8fd19d67d7beb4a9",
        "cache_hash":
            "fa56ce5a99fec776004f11604951feaf138d164c17c34a332755d35de4467ad6",
    },
}


def pct(a, b):
    return 100 * a / b if b else np.nan


def oracle_metrics(pred, truth, status, minimum_errors):
    visible = status == "visible"
    present = np.isfinite(pred).all(axis=1)

    errors = np.linalg.norm(pred - truth, axis=1)

    result = {}

    for tolerance in [5, 10]:
        oracle = (
            visible
            & np.isfinite(minimum_errors)
            & (minimum_errors <= tolerance)
        )

        selected = (
            visible
            & present
            & (errors <= tolerance)
        )

        selection_failures = oracle & ~selected
        detector_failures = visible & ~oracle

        require(
            not (selected & ~oracle).any(),
            "Selected correct prediction missing from oracle",
        )

        result.update({
            f"oracle_correct_{tolerance}":
                int(oracle.sum()),
            f"oracle_recall_{tolerance}_pct":
                pct(oracle.sum(), visible.sum()),
            f"selection_failures_{tolerance}":
                int(selection_failures.sum()),
            f"detector_failures_{tolerance}":
                int(detector_failures.sum()),
        })

    return result


def main():
    require(
        not OUTPUT.exists(),
        f"Refusing to overwrite {OUTPUT}",
    )

    require(
        sha(FROZEN) == FROZEN_HASH,
        "Frozen Tracking V1 configuration changed",
    )

    print("=== PHASE 13.5D.2 FULL TrackNetV2 EVALUATION ===")

    source_hashes = {}
    loaded = {}

    registry = json.loads(REGISTRY.read_text())

    source_hashes[str(REGISTRY)] = sha(REGISTRY)
    source_hashes[str(FROZEN)] = FROZEN_HASH

    # Verify all prediction sources before reading annotations.
    for rally, case in CASES.items():
        directory = ROOT / f"tracknetv2_{rally}_round_001"

        source_hashes.update(
            verify_fingerprints(
                directory,
                "fingerprints.sha256",
            )
        )

        require(
            sha(directory / "raw_heatmaps.npz")
            == case["cache_hash"],
            "Unexpected raw heatmap fingerprint",
        )

        manifest = json.loads(
            (directory / "capture_manifest.json").read_text()
        )

        require(
            manifest["model"] == "TrackNetV2 tennis"
            and manifest["model_parameters"] == 11334147,
            "Unexpected TrackNetV2 model",
        )

        spec = registry["rallies"][rally]
        n = case["end"] - case["start"] + 1

        require(
            manifest["ground_truth_access"] is False
            and manifest["accuracy_evaluated"] is False,
            "Inference isolation mismatch",
        )

        require(
            spec["sha256"] == case["video_hash"]
            == manifest["video"]["sha256"],
            "Video fingerprint mismatch",
        )

        require(
            spec["start_frame"] == case["start"]
            == manifest["video"]["start_frame"]
            and spec["end_frame"] == case["end"]
            == manifest["video"]["end_frame"],
            "Frame interval mismatch",
        )

        require(
            spec["validation_frames"] == n,
            "Unexpected rally length",
        )

        require(
            (spec["width"], spec["height"])
            == (1728, 1080)
            == (
                manifest["video"]["width"],
                manifest["video"]["height"],
            ),
            "Video dimensions mismatch",
        )

        p = pd.read_csv(
            directory / "threshold_predictions.csv"
        )

        c = pd.read_csv(
            directory / "threshold_candidates.csv"
        )

        require(len(p) == n * 5, "Prediction length mismatch")

        require(
            not p.duplicated(["threshold", "frame"]).any(),
            "Duplicate predictions",
        )

        require(
            not c.duplicated(
                ["threshold", "frame", "candidate_rank"]
            ).any(),
            "Duplicate candidates",
        )

        require(
            sorted(p.threshold.unique()) == THRESHOLDS,
            "Unexpected thresholds",
        )

        require(
            c.threshold.isin(THRESHOLDS).all()
            and c.frame.between(
                case["start"], case["end"]
            ).all(),
            "Unexpected candidate keys",
        )

        require(
            p.candidate_count.sum() == len(c),
            "Candidate count mismatch",
        )

        fmap_path = (
            ROOT / rally / "predictions_v1/frame_map.csv"
        )

        fmap = pd.read_csv(fmap_path)

        require(
            fmap.frame.tolist() == list(range(n)),
            "Local frame alignment mismatch",
        )

        require(
            fmap.original_frame.tolist()
            == list(range(case["start"], case["end"] + 1)),
            "Original frame alignment mismatch",
        )

        source_hashes[str(fmap_path)] = sha(fmap_path)

        loaded[rally] = (p, c, fmap)

        print(f"{rally}: prediction integrity PASS")

    print("\nAll prediction sources verified.")

    # Verify previously saved YOLO comparison results.
    previous_dir = ROOT / "evaluation_v1"

    previous_manifest_path = (
        previous_dir / "evaluation_manifest.json"
    )

    previous_manifest = json.loads(
        previous_manifest_path.read_text()
    )

    require(
        previous_manifest["configuration_sha256"]
        == FROZEN_HASH,
        "Previous evaluation configuration mismatch",
    )

    require(
        previous_manifest["registry_sha256"]
        == sha(REGISTRY),
        "Previous evaluation registry mismatch",
    )

    for name, expected in previous_manifest["outputs"].items():
        path = previous_dir / name

        require(
            sha(path) == expected,
            f"Previous evaluation changed: {name}",
        )

        source_hashes[str(path)] = expected

    source_hashes[str(previous_manifest_path)] = (
        sha(previous_manifest_path)
    )

    wasb_dir = ROOT / "wasb_full_evaluation_round_001"

    source_hashes.update(
        verify_fingerprints(
            wasb_dir,
            "fingerprints.sha256",
        )
    )

    wasb_manifest = json.loads(
        (wasb_dir / "evaluation_manifest.json").read_text()
    )

    require(
        wasb_manifest["diagnostic_data"] is True
        and wasb_manifest["frames"] == 408
        and wasb_manifest["visible_frames"] == 390
        and wasb_manifest["thresholds"] == THRESHOLDS,
        "WASB benchmark mismatch",
    )

    require(
        wasb_manifest["original_metrics_sha256"]
        == sha("scripts/evaluate_independent.py"),
        "Metric definitions changed",
    )

    for rally in CASES:
        ann_path = ROOT / rally / "annotations.csv"

        require(
            wasb_manifest["source_fingerprints"][str(ann_path)]
            == previous_manifest["inputs"][rally]["annotation_sha256"],
            "WASB annotation provenance mismatch",
        )

    wasb_summary = pd.read_csv(
        wasb_dir / "wasb_comparison.csv"
    )

    require(
        len(wasb_summary) == 15,
        "Expected fifteen WASB comparison rows",
    )

    print("Saved WASB comparison integrity: PASS")

    summaries = []
    frame_rows = []
    candidate_rows = []
    pools = {t: [] for t in THRESHOLDS}

    print("\n=== EVALUATING BOTH DIAGNOSTIC RALLIES ===")

    for rally, case in CASES.items():
        p, c, fmap = loaded[rally]

        ann_path = ROOT / rally / "annotations.csv"

        annotation_hash = sha(ann_path)

        require(
            annotation_hash
            == previous_manifest["inputs"][rally][
                "annotation_sha256"
            ],
            "Annotations differ from previous YOLO evaluation",
        )

        source_hashes[str(ann_path)] = annotation_hash

        ann = pd.read_csv(ann_path)

        require(
            ann.frame.tolist() == fmap.frame.tolist(),
            "Annotation frame mismatch",
        )

        require(
            ann.video_sha256.eq(case["video_hash"]).all(),
            "Annotation video fingerprint mismatch",
        )

        truth = ann[["ball_x", "ball_y"]].to_numpy(float)
        status = ann.status.to_numpy()
        visible = status == "visible"

        require(
            np.isin(
                status,
                ["visible", "uncertain", "not_visible"],
            ).all(),
            "Unknown annotation status",
        )

        for label in ["visible", "uncertain", "not_visible"]:
            require(
                int((status == label).sum()) == case[label],
                f"Annotation status count mismatch: {label}",
            )

        require(
            np.isfinite(truth[visible]).all()
            and np.isnan(truth[~visible]).all(),
            "Annotation coordinate mismatch",
        )

        require(
            ((truth[visible] >= 0)
             & (truth[visible] < [1728, 1080])).all(),
            "Annotation coordinates out of bounds",
        )

        originals = fmap.original_frame.tolist()
        n = len(originals)

        for threshold in THRESHOLDS:
            selected = (
                p.loc[p.threshold == threshold]
                .sort_values("frame")
                .reset_index(drop=True)
            )

            require(
                selected.frame.tolist() == originals,
                "Prediction alignment mismatch",
            )

            positions = selected[["x", "y"]].to_numpy(float)
            present = np.isfinite(positions).all(axis=1)

            require(
                (present | np.isnan(positions).all(axis=1)).all(),
                "Invalid prediction coordinates",
            )

            require(
                selected.detected.isin([True, False]).all()
                and np.array_equal(
                    present,
                    selected.detected.to_numpy(bool),
                ),
                "Detection flag mismatch",
            )

            require(
                ((positions[present] >= 0)
                 & (positions[present] < [1728, 1080])).all(),
                "Prediction out of bounds",
            )

            groups = {
                int(frame): group.sort_values("candidate_rank")
                for frame, group in
                c.loc[c.threshold == threshold].groupby("frame")
            }

            minimum_errors = np.full(n, np.nan)

            selected_errors = np.linalg.norm(
                positions - truth,
                axis=1,
            )

            for i, frame in enumerate(originals):
                group = groups.get(frame)

                count = 0 if group is None else len(group)

                require(
                    count == selected.loc[i, "candidate_count"],
                    "Candidate count mismatch",
                )

                require(
                    bool(count) == present[i],
                    "Prediction and candidate mismatch",
                )

                if count:
                    require(
                        group.candidate_rank.tolist()
                        == list(range(1, count + 1)),
                        "Invalid candidate ranks",
                    )

                    require(
                        group.selected.tolist()
                        == [True] + [False] * (count - 1),
                        "Invalid candidate selection flags",
                    )

                    require(
                        group.peak_probability.gt(threshold).all(),
                        "Candidate violates threshold",
                    )

                    require(
                        group.heatmap_mass.is_monotonic_decreasing,
                        "Candidate ranking mismatch",
                    )

                    coords = group[["x", "y"]].to_numpy(float)

                    require(
                        np.isfinite(coords).all()
                        and ((coords >= 0)
                             & (coords < [1728, 1080])).all(),
                        "Invalid candidate coordinates",
                    )

                    np.testing.assert_allclose(
                        positions[i],
                        coords[0],
                        atol=1e-8,
                        rtol=0,
                    )

                    if visible[i]:
                        errors = np.linalg.norm(
                            coords - truth[i],
                            axis=1,
                        )

                        minimum_errors[i] = errors.min()
                    else:
                        errors = np.full(count, np.nan)

                    for row, error in zip(
                        group.to_dict("records"), errors
                    ):
                        candidate_rows.append({
                            "rally": rally,
                            **row,
                            "annotation_frame": i,
                            "status": status[i],
                            "error_px": error,
                        })

                frame_rows.append({
                    "rally": rally,
                    "threshold": threshold,
                    "original_frame": frame,
                    "annotation_frame": i,
                    "status": status[i],
                    "truth_x": truth[i, 0],
                    "truth_y": truth[i, 1],
                    "prediction_x": positions[i, 0],
                    "prediction_y": positions[i, 1],
                    "selected_error_px": selected_errors[i],
                    "minimum_candidate_error_px": minimum_errors[i],
                    "candidate_count": count,
                })

            result = {
                **metrics(positions, truth, status),
                **oracle_metrics(
                    positions, truth, status, minimum_errors
                ),
            }

            summaries.append({
                "rally": rally,
                "method": f"tracknetv2_{threshold:.2f}",
                "threshold": threshold,
                **result,
            })

            pools[threshold].append((
                positions,
                truth,
                status,
                minimum_errors,
            ))

            print(
                f"{rally} | threshold={threshold:.2f} | "
                f"correct={result['correct_10']} | "
                f"false={result['false_predictions_10']} | "
                f"precision={result['confirmed_precision_10_pct']:.2f}% | "
                f"recall={result['recall_10_pct']:.2f}%"
            )

    # Pool actual frame-level results, not rally averages.
    for threshold, entries in pools.items():
        positions, truth, status, minimum_errors = (
            np.concatenate(items, axis=0)
            for items in zip(*entries)
        )

        summaries.append({
            "rally": "combined",
            "method": f"tracknetv2_{threshold:.2f}",
            "threshold": threshold,
            **metrics(positions, truth, status),
            **oracle_metrics(
                positions, truth, status, minimum_errors
            ),
        })

    summary = pd.DataFrame(summaries)
    details = pd.DataFrame(frame_rows)
    candidate_details = pd.DataFrame(candidate_rows)

    require(len(summary) == 15, "Summary count mismatch")
    require(len(details) == 2040, "Frame count mismatch")
    require(len(candidate_details) == 1497, "Candidate count mismatch")

    combined = summary.loc[
        summary.rally == "combined"
    ].copy()

    require(
        combined.frames.eq(408).all()
        and combined.visible.eq(390).all(),
        "Combined frame count mismatch",
    )

    for tolerance in [5, 10]:
        require(
            (
                summary[f"correct_{tolerance}"]
                + summary[f"selection_failures_{tolerance}"]
                == summary[f"oracle_correct_{tolerance}"]
            ).all(),
            "Oracle accounting mismatch",
        )

        require(
            (
                summary[f"oracle_correct_{tolerance}"]
                + summary[f"detector_failures_{tolerance}"]
                == summary.visible
            ).all(),
            "Detector accounting mismatch",
        )

    previous = pd.read_csv(previous_dir / "comparison.csv")

    baseline = previous.loc[
        previous.method.isin([
            "original_ai",
            "original_etl",
            "tracking_v1",
        ])
    ].copy()

    require(
        len(baseline) == 9,
        "Expected nine saved baseline comparison rows",
    )

    comparison = pd.concat(
        [baseline, wasb_summary, summary],
        ignore_index=True,
        sort=False,
    )

    require(
        len(comparison) == 39,
        "Unexpected combined comparison row count",
    )

    # Confirm every input is unchanged before saving results.
    for path, expected in source_hashes.items():
        require(
            sha(path) == expected,
            f"Input changed: {path}",
        )

    OUTPUT.mkdir(parents=False, exist_ok=False)

    for name, df in [
        ("tracknetv2_comparison.csv", summary),
        ("frame_errors.csv", details),
        ("candidate_errors.csv", candidate_details),
        ("detector_comparison.csv", comparison),
    ]:
        df.to_csv(OUTPUT / name, index=False, mode="x")

    manifest = {
        "phase": "13.5D.2",
        "experiment": OUTPUT.name,
        "diagnostic_data": True,
        "thresholds": THRESHOLDS,
        "frames": 408,
        "visible_frames": 390,
        "uncertain_frames": 14,
        "not_visible_frames": 4,
        "new_model_forward_passes": 0,
        "ground_truth_used_for_inference": False,
        "production_threshold_selected": False,
        "source_fingerprints": source_hashes,
        "evaluator_sha256": sha(__file__),
        "original_metrics_sha256": sha(
            "scripts/evaluate_independent.py"
        ),
        "metrics": (
            "Original evaluator definitions; "
            "visible-only precision and confirmed precision "
            "reported separately; uncertain excluded from "
            "accuracy; combined metrics pooled by frame."
        ),
        "outputs": {
            path.name: sha(path)
            for path in OUTPUT.iterdir()
            if path.is_file()
        },
    }

    with (OUTPUT / "evaluation_manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    with (OUTPUT / "fingerprints.sha256").open("x") as f:
        for path in sorted(OUTPUT.iterdir()):
            if path.name != "fingerprints.sha256":
                f.write(f"{sha(path)}  {path.name}\n")

    columns = [
        "method",
        "predictions",
        "coverage_pct",
        "rmse_px",
        "max_error_px",
        "correct_10",
        "false_predictions_10",
        "precision_10_pct",
        "confirmed_precision_10_pct",
        "recall_10_pct",
        "oracle_recall_10_pct",
        "selection_failures_10",
        "detector_failures_10",
    ]

    print("\n=== COMBINED DETECTOR COMPARISON ===")

    print(
        comparison.loc[
            comparison.rally == "combined",
            columns,
        ].round(3).to_string(index=False)
    )

    print("\n=== FULL TrackNetV2 EVALUATION COMPLETE ===")
    print("Frames evaluated: 408")
    print("Visible frames: 390")
    print("New model forward passes: 0")
    print("Original predictions modified: No")
    print("Production threshold selected: No")
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
