"""Phase 13.4R: evaluate saved WASB smoke-test predictions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.evaluate_independent import metrics, sha, require

from . import smoke_real_v1 as baseline


ROOT = baseline.ROOT / "output/independent_validation"

CACHED = ROOT / "wasb_cached_diagnostic_round_001"
HEATMAPS = ROOT / "wasb_heatmap_diagnostic_round_001"
SMOKE = ROOT / "wasb_smoke_round_001"

ANNOTATIONS = ROOT / "independent_001/annotations.csv"
REGISTRY = ROOT / "footage_manifest.json"
FRAME_MAP = ROOT / "independent_001/predictions_v1/frame_map.csv"

OUTPUT = ROOT / "wasb_smoke_evaluation_round_001"

THRESHOLDS = [0.05, 0.10, 0.20, 0.30, 0.50]

VIDEO_HASH = (
    "57a22cb2de9864c622bf37dde4ea133838"
    "5d53b154d43be47d49efc553a0e15b"
)

FROZEN_HASH = (
    "e170666084d1d6823427b2a4918edd8a0"
    "32e707cca08e73a1fe7c248371e3fa2"
)


def verify_fingerprints(directory, filename):
    fingerprints = {}

    for line in (directory / filename).read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        path = directory / name

        require(
            sha(path) == expected,
            f"Fingerprint mismatch: {path}",
        )

        fingerprints[str(path)] = expected

        print(f"Integrity PASS: {name}")

    return fingerprints


def pct(a, b):
    return 100 * a / b if b else np.nan


def main():
    print("\n=== PHASE 13.4R WASB EVALUATION ===")

    require(
        not OUTPUT.exists(),
        f"Output already exists: {OUTPUT}",
    )

    source_hashes = {}

    print("\n=== VERIFYING SAVED PREDICTIONS ===")

    for directory, filename in [
        (SMOKE, "fingerprints.sha256"),
        (HEATMAPS, "fingerprints.sha256"),
        (CACHED, "prediction_fingerprints.sha256"),
    ]:
        source_hashes.update(
            verify_fingerprints(directory, filename)
        )

    frozen = baseline.ROOT / "configs/tracking_v1_frozen.json"

    require(
        sha(frozen) == FROZEN_HASH,
        "Frozen Tracking V1 configuration changed",
    )

    source_hashes[str(frozen)] = FROZEN_HASH

    predictions = pd.read_csv(
        CACHED / "threshold_predictions.csv"
    )

    candidates = pd.read_csv(
        CACHED / "threshold_candidates.csv"
    )

    require(len(predictions) == 45, "Expected 45 predictions")
    require(len(candidates) == 54, "Expected 54 candidate rows")

    require(
        not predictions.duplicated(
            ["threshold", "frame"]
        ).any(),
        "Duplicate prediction rows",
    )

    require(
        not candidates.duplicated(
            ["threshold", "frame", "candidate_rank"]
        ).any(),
        "Duplicate candidate ranks",
    )

    require(
        sorted(predictions.threshold.unique().tolist())
        == THRESHOLDS,
        "Unexpected thresholds",
    )

    require(
        int(predictions.candidate_count.sum()) == len(candidates),
        "Candidate count mismatch",
    )

    require(
        candidates.threshold.isin(THRESHOLDS).all()
        and candidates.frame.between(15, 23).all(),
        "Unexpected candidate keys",
    )

    print("\n=== VERIFYING FRAME ALIGNMENT ===")

    registry = json.loads(REGISTRY.read_text())
    spec = registry["rallies"]["independent_001"]

    require(spec["sha256"] == VIDEO_HASH, "Video hash mismatch")
    require(spec["start_frame"] == 15, "Unexpected start frame")
    require(spec["end_frame"] == 314, "Unexpected end frame")
    require(spec["validation_frames"] == 300, "Unexpected length")
    require(
        (spec["width"], spec["height"]) == (1728, 1080),
        "Unexpected dimensions",
    )

    fmap = pd.read_csv(FRAME_MAP)

    require(
        fmap["frame"].tolist() == list(range(300)),
        "Invalid local frame map",
    )

    require(
        fmap["original_frame"].tolist()
        == list(range(15, 315)),
        "Invalid original frame map",
    )

    mapping = fmap.set_index("original_frame")["frame"]

    original_frames = list(range(15, 24))
    local_frames = mapping.loc[original_frames].tolist()

    require(
        local_frames == list(range(9)),
        "Smoke-test alignment failed",
    )

    print("Original frames:", original_frames)
    print("Annotation frames:", local_frames)
    print("Frame alignment: PASS")

    print("\n=== LOADING ANNOTATIONS FOR EVALUATION ===")

    annotation_hash = sha(ANNOTATIONS)
    annotations = pd.read_csv(ANNOTATIONS)

    require(len(annotations) == 300, "Annotation length mismatch")

    require(
        annotations["frame"].tolist() == list(range(300)),
        "Annotation alignment mismatch",
    )

    require(
        annotations["video_sha256"].eq(VIDEO_HASH).all(),
        "Annotation video fingerprint mismatch",
    )

    annotations = (
        annotations.set_index("frame")
        .loc[local_frames]
        .reset_index()
    )

    truth = annotations[["ball_x", "ball_y"]].to_numpy(float)
    status = annotations["status"].to_numpy()

    visible = status == "visible"

    require(
        np.isin(
            status,
            ["visible", "uncertain", "not_visible"],
        ).all(),
        "Unexpected annotation status",
    )

    require(
        np.isfinite(truth[visible]).all(),
        "Invalid visible annotation",
    )

    require(
        np.isnan(truth[~visible]).all(),
        "Unexpected unscored annotation coordinates",
    )

    require(
        ((truth[visible] >= 0)
         & (truth[visible] < [1728, 1080])).all(),
        "Annotation out of bounds",
    )

    print("Visible frames:", int(visible.sum()))
    print("Uncertain frames:", int((status == "uncertain").sum()))
    print("Invisible frames:", int((status == "not_visible").sum()))

    summaries = []
    frame_details = []
    candidate_details = []

    print("\n=== EVALUATING SAVED THRESHOLDS ===")

    for threshold in THRESHOLDS:
        p = (
            predictions.loc[predictions.threshold == threshold]
            .sort_values("frame")
            .reset_index(drop=True)
        )

        require(
            p.frame.tolist() == original_frames,
            "Prediction frame mismatch",
        )

        positions = p[["x", "y"]].to_numpy(float)

        present = np.isfinite(positions).all(axis=1)

        require(
            (present | np.isnan(positions).all(axis=1)).all(),
            "Invalid prediction coordinate pair",
        )

        require(
            ((positions[present] >= 0)
             & (positions[present] < [1728, 1080])).all(),
            "Prediction out of bounds",
        )

        require(
            p.detected.isin([True, False]).all()
            and np.array_equal(
                present, p.detected.to_numpy(bool)
            ),
            "Detection flag mismatch",
        )

        result = metrics(positions, truth, status)

        oracle_5 = 0
        oracle_10 = 0
        selection_failures = 0
        detector_failures = 0

        for i, original_frame in enumerate(original_frames):

            group = candidates.loc[
                (candidates.threshold == threshold)
                & (candidates.frame == original_frame)
            ].sort_values("candidate_rank")

            require(
                len(group) == int(p.loc[i, "candidate_count"]),
                "Candidate count mismatch",
            )

            require(
                group.candidate_rank.tolist()
                == list(range(1, len(group) + 1)),
                "Invalid candidate ranks",
            )

            require(
                present[i] == bool(len(group)),
                "Detection/candidate mismatch",
            )

            if len(group):
                best = group.iloc[0]

                np.testing.assert_allclose(
                    positions[i],
                    [best.x, best.y],
                    rtol=0,
                    atol=1e-8,
                )

                require(
                    group.selected.isin([True, False]).all()
                    and group.selected.tolist()
                    == [True] + [False] * (len(group) - 1),
                    "Invalid selection flags",
                )

            selected_error = np.nan
            minimum_error = np.nan

            correct_5 = False
            correct_10 = False

            if visible[i] and present[i]:
                selected_error = float(
                    np.linalg.norm(positions[i] - truth[i])
                )

            if len(group):
                coords = group[["x", "y"]].to_numpy(float)

                require(
                    np.isfinite(coords).all()
                    and ((coords >= 0)
                         & (coords < [1728, 1080])).all(),
                    "Invalid candidate coordinates",
                )

                require(
                    group.peak_probability.gt(threshold).all(),
                    "Candidate violates threshold",
                )

                if visible[i]:
                    errors = np.linalg.norm(
                        coords - truth[i], axis=1
                    )

                    minimum_error = float(errors.min())

                    correct_5 = minimum_error <= 5
                    correct_10 = minimum_error <= 10

                else:
                    errors = np.full(len(group), np.nan)

                for row, error in zip(
                    group.to_dict("records"), errors
                ):
                    candidate_details.append({
                        **row,
                        "annotation_frame": local_frames[i],
                        "status": status[i],
                        "error_px": error,
                    })

            if visible[i]:
                oracle_5 += int(correct_5)
                oracle_10 += int(correct_10)

                selected_correct = (
                    present[i] and selected_error <= 10
                )

                if correct_10 and not selected_correct:
                    selection_failures += 1

                if not correct_10:
                    detector_failures += 1

            frame_details.append({
                "threshold": threshold,
                "original_frame": original_frame,
                "annotation_frame": local_frames[i],
                "status": status[i],
                "truth_x": truth[i, 0],
                "truth_y": truth[i, 1],
                "prediction_x": positions[i, 0],
                "prediction_y": positions[i, 1],
                "selected_error_px": selected_error,
                "minimum_candidate_error_px": minimum_error,
                "candidate_count": len(group),
                "oracle_correct_10": (
                    correct_10 if visible[i] else None
                ),
            })

        require(
            result["correct_10"] + selection_failures
            == oracle_10,
            "Oracle accounting mismatch",
        )

        require(
            oracle_10 + detector_failures == int(visible.sum()),
            "Detector accounting mismatch",
        )

        summaries.append({
            "threshold": threshold,
            **result,
            "oracle_correct_5": oracle_5,
            "oracle_correct_10": oracle_10,
            "oracle_recall_5_pct": pct(
                oracle_5, visible.sum()
            ),
            "oracle_recall_10_pct": pct(
                oracle_10, visible.sum()
            ),
            "selection_failures_10": selection_failures,
            "detector_failures_10": detector_failures,
        })

    summary = pd.DataFrame(summaries)
    details = pd.DataFrame(frame_details)
    candidate_errors = pd.DataFrame(candidate_details)

    require(len(details) == 45, "Frame detail count mismatch")
    require(len(candidate_errors) == 54, "Candidate detail count mismatch")

    print("\n=== VERIFYING INPUTS REMAIN UNCHANGED ===")

    require(
        sha(ANNOTATIONS) == annotation_hash,
        "Annotations changed",
    )

    for path, expected in source_hashes.items():
        require(sha(path) == expected, f"Input changed: {path}")

    OUTPUT.mkdir(parents=False, exist_ok=False)

    for name, df in [
        ("comparison.csv", summary),
        ("frame_errors.csv", details),
        ("candidate_errors.csv", candidate_errors),
    ]:
        df.to_csv(
            OUTPUT / name,
            index=False,
            mode="x",
        )

    manifest = {
        "phase": "13.4R",
        "experiment": "wasb_smoke_evaluation_round_001",
        "rally": "independent_001",
        "original_frames": original_frames,
        "annotation_frames": local_frames,
        "thresholds": THRESHOLDS,
        "annotation_sha256": annotation_hash,
        "registry_sha256": sha(REGISTRY),
        "frame_map_sha256": sha(FRAME_MAP),
        "evaluator_sha256": sha(__file__),
        "original_metrics_sha256": sha(
            baseline.ROOT / "scripts/evaluate_independent.py"
        ),
        "source_fingerprints": source_hashes,
        "new_inference_passes": 0,
        "ground_truth_used_for_inference": False,
        "evaluation_only": True,
        "diagnostic_data": True,
        "production_threshold_selected": False,
        "oracle_definition": (
            "Visible frames with any candidate "
            "within the specified pixel tolerance"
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
        "threshold",
        "predictions",
        "coverage_pct",
        "rmse_px",
        "max_error_px",
        "correct_10",
        "false_predictions_10",
        "precision_10_pct",
        "recall_10_pct",
        "oracle_recall_10_pct",
        "selection_failures_10",
        "detector_failures_10",
        "uncertain_predictions",
    ]

    print("\n=== WASB SMOKE TEST COMPARISON ===")
    print(summary[columns].round(3).to_string(index=False))

    print("\n=== EVALUATION COMPLETE ===")
    print("New inference passes: 0")
    print("Original predictions modified: No")
    print("Production threshold selected: No")
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
