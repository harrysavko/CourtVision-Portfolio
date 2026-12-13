"""Phase 12.8.5: visual inspection of cached false detections.

Decode original footage and visualize existing predictions.
No YOLO inference or production modifications.
"""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


ROOT = Path("output/independent_validation")
DIAGNOSTICS = ROOT / "diagnostic_v1_round_001"
CLUSTERS = ROOT / "diagnostic_clusters_round_001"
OUT = ROOT / "diagnostic_visual_round_001"

CROP_RADIUS = 65

GREEN = (60, 230, 80)
RED = (50, 50, 255)
ORANGE = (0, 180, 255)
CYAN = (255, 220, 0)
WHITE = (255, 255, 255)


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_artifacts(directory, manifest_name):
    manifest = json.loads(
        (directory / manifest_name).read_text()
    )

    for name, expected in manifest["output_sha256"].items():
        if fingerprint(directory / name) != expected:
            raise ValueError(f"Artifact changed: {name}")

    return manifest


def save_image(path, image):
    """Write exclusively, preventing accidental overwrites."""
    success, encoded = cv2.imencode(
        path.suffix, image
    )

    if not success:
        raise RuntimeError(f"Image encoding failed: {path}")

    with path.open("xb") as f:
        f.write(encoded.tobytes())


def point(x, y):
    return int(round(x)), int(round(y))


def label(image, text, xy, color=WHITE, scale=0.55):
    cv2.putText(
        image, text, xy,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale, (0, 0, 0), 3, cv2.LINE_AA,
    )

    cv2.putText(
        image, text, xy,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale, color, 1, cv2.LINE_AA,
    )


def select_examples(summary, members, matches):
    """Select high-confidence and separated examples."""

    cases = []

    for row in summary.itertuples(index=False):
        group = members.loc[
            members["cluster_id"].eq(row.cluster_id)
            & members["scope"].eq("all_passes")
        ].copy()

        if group.empty:
            raise ValueError(
                f"Missing members: {row.cluster_id}"
            )

        group = group.sort_values(
            ["confidence", "frame"],
            ascending=[False, True],
        )

        first = group.iloc[0]

        choices = [
            ("highest_confidence", first)
        ]

        remaining = group.loc[
            group["frame"].ne(first["frame"])
        ].copy()

        # Prefer a frame where a correct alternative existed.
        preferred = matches.loc[
            matches["cluster_id"].eq(row.cluster_id)
            & matches["method"].eq("tracking_v1")
            & matches["correct_candidates_10"].gt(0),
            "frame",
        ]

        preferred_rows = remaining.loc[
            remaining["frame"].isin(preferred)
        ]

        if not preferred_rows.empty:
            remaining = preferred_rows.copy()

        if not remaining.empty:
            remaining["separation"] = (
                remaining["frame"] - first["frame"]
            ).abs()

            second = remaining.sort_values(
                ["separation", "confidence"],
                ascending=[False, False],
            ).iloc[0]

            choices.append(
                ("separated_example", second)
            )

        for reason, candidate in choices:
            case = candidate.to_dict()

            case.update({
                "cluster_id": row.cluster_id,
                "cluster_center_x": row.center_x,
                "cluster_center_y": row.center_y,
                "cluster_support": row.distinct_false_frames,
                "selection_reason": reason,
            })

            cases.append(case)

    return pd.DataFrame(cases)


def annotate(image, case, candidates, prediction):
    overlay = image.copy()

    # Display candidates from the selected detector pass.
    for row in candidates.itertuples(index=False):
        color = GREEN if row.correct_10 else ORANGE

        cv2.rectangle(
            overlay,
            point(row.x1, row.y1),
            point(row.x2, row.y2),
            color, 2,
        )

        label(
            overlay,
            f"{row.confidence:.3f}",
            point(row.x1, max(18, row.y1 - 7)),
            color,
        )

    truth = point(case["truth_x"], case["truth_y"])

    cv2.circle(overlay, truth, 12, GREEN, 2)

    cv2.drawMarker(
        overlay, truth, GREEN,
        cv2.MARKER_CROSS, 20, 2,
    )

    label(
        overlay,
        "ANNOTATED BALL",
        (truth[0] + 15, max(20, truth[1] - 15)),
        GREEN,
    )

    center = point(
        case["cluster_center_x"],
        case["cluster_center_y"],
    )

    cv2.circle(overlay, center, 22, RED, 2)

    label(
        overlay,
        "FALSE CLUSTER",
        (center[0] + 25, max(20, center[1] - 20)),
        RED,
    )

    if (
        np.isfinite(prediction["prediction_x"])
        and np.isfinite(prediction["prediction_y"])
    ):
        pred = point(
            prediction["prediction_x"],
            prediction["prediction_y"],
        )

        cv2.drawMarker(
            overlay, pred, CYAN,
            cv2.MARKER_TILTED_CROSS, 28, 2,
        )

        label(
            overlay,
            "TRACKING V1",
            (pred[0] + 25, pred[1] + 25),
            CYAN,
        )

    label(
        overlay,
        (
            f"{case['rally']} | "
            f"local frame {case['frame']} | "
            f"original frame {case['original_frame']}"
        ),
        (20, 30),
        WHITE, 0.7,
    )

    return overlay


def crop_object(image, x, y):
    x, y = point(x, y)

    h, w = image.shape[:2]

    return image[
        max(0, y - CROP_RADIUS):min(h, y + CROP_RADIUS),
        max(0, x - CROP_RADIUS):min(w, x + CROP_RADIUS),
    ].copy()


def contact_sheet(items):
    """Two columns, with enlarged unmarked object crops."""

    tile_w = 460
    tile_h = 275
    cols = 2

    rows = (len(items) + cols - 1) // cols

    sheet = np.full(
        (rows * tile_h, cols * tile_w, 3),
        25,
        dtype=np.uint8,
    )

    for i, (case, crop) in enumerate(items):
        x = (i % cols) * tile_w
        y = (i // cols) * tile_h

        tile = sheet[
            y:y + tile_h,
            x:x + tile_w,
        ]

        enlarged = cv2.resize(
            crop, (190, 190),
            interpolation=cv2.INTER_NEAREST,
        )

        tile[40:230, 12:202] = enlarged

        name = case["cluster_id"].split("_")[-1]

        label(
            tile, f"Cluster {name}",
            (12, 25), WHITE, 0.7,
        )

        lines = [
            f"Local: {case['frame']}",
            f"Original: {case['original_frame']}",
            f"Detector: {case['detector']}",
            f"Conf: {case['confidence']:.3f}",
            f"Error: {case['error_px']:.1f}px",
            f"Support: {case['cluster_support']}",
            f"X: {case['cluster_center_x']:.1f}",
            f"Y: {case['cluster_center_y']:.1f}",
        ]

        for j, line in enumerate(lines):
            label(
                tile, line,
                (215, 58 + 22 * j),
                WHITE, 0.48,
            )

        label(
            tile,
            case["selection_reason"],
            (12, 255),
            WHITE, 0.5,
        )

    return sheet


def main():
    if OUT.exists():
        raise FileExistsError(OUT)

    verify_artifacts(
        DIAGNOSTICS,
        "diagnostic_manifest.json",
    )

    cluster_manifest = verify_artifacts(
        CLUSTERS,
        "cluster_manifest.json",
    )

    if fingerprint(
        DIAGNOSTICS / "diagnostic_manifest.json"
    ) != cluster_manifest["input_manifest_sha256"]:
        raise ValueError("Diagnostic manifest mismatch")

    registry = json.loads(
        (ROOT / "footage_manifest.json").read_text()
    )

    summary = pd.read_csv(
        CLUSTERS / "cluster_summary.csv"
    )

    summary = summary.loc[
        summary["scope"].eq("all_passes")
    ].copy()

    members = pd.read_csv(
        CLUSTERS / "cluster_members.csv"
    )

    matches = pd.read_csv(
        CLUSTERS / "cluster_prediction_matches.csv"
    )

    candidates = pd.read_csv(
        DIAGNOSTICS / "candidate_errors.csv"
    )

    predictions = pd.read_csv(
        DIAGNOSTICS / "prediction_failure_details.csv"
    )

    predictions = predictions.loc[
        predictions["method"].eq("tracking_v1")
    ]

    cases = select_examples(
        summary, members, matches
    )

    # Verify footage and exact frame alignment before writing.
    for rally in cases["rally"].unique():
        spec = registry["rallies"][rally]

        video = Path(spec["video"])

        if fingerprint(video) != spec["sha256"]:
            raise ValueError(
                f"Original footage changed: {video}"
            )

        mapping = pd.read_csv(
            ROOT / rally / "predictions_v1" / "frame_map.csv"
        )

        assert mapping["frame"].tolist() == list(
            range(spec["validation_frames"])
        )

        assert mapping["original_frame"].tolist() == list(
            range(spec["start_frame"], spec["end_frame"] + 1)
        )

    cases["original_frame"] = [
        int(row.frame)
        + registry["rallies"][row.rally]["start_frame"]
        for row in cases.itertuples(index=False)
    ]

    OUT.mkdir(parents=True, exist_ok=False)

    for rally, group in cases.groupby("rally"):
        print(f"\n===== {rally} =====")

        spec = registry["rallies"][rally]
        directory = OUT / rally
        directory.mkdir()

        frame_cases = {
            int(frame): subset
            for frame, subset in group.groupby(
                "original_frame"
            )
        }

        cap = cv2.VideoCapture(spec["video"])

        if not cap.isOpened():
            raise RuntimeError("Unable to open footage")

        items = []
        completed = 0

        try:
            # Sequential decoding maintains original-frame alignment.
            for original_frame in range(max(frame_cases) + 1):
                ok, image = cap.read()

                if not ok:
                    raise RuntimeError(
                        f"Decode failed at {original_frame}"
                    )

                if original_frame not in frame_cases:
                    continue

                assert image.shape[:2] == (
                    spec["height"], spec["width"]
                )

                for _, case in frame_cases[
                    original_frame
                ].iterrows():

                    frame = int(case["frame"])

                    pool = candidates.loc[
                        candidates["rally"].eq(rally)
                        & candidates["frame"].eq(frame)
                        & candidates["detector"].eq(
                            case["detector"]
                        )
                    ]

                    pred = predictions.loc[
                        predictions["rally"].eq(rally)
                        & predictions["frame"].eq(frame)
                    ]

                    assert len(pred) == 1

                    overlay = annotate(
                        image, case, pool, pred.iloc[0]
                    )

                    crop = crop_object(
                        image,
                        case["cluster_center_x"],
                        case["cluster_center_y"],
                    )

                    cluster_number = (
                        case["cluster_id"].split("_")[-1]
                    )

                    stem = (
                        f"cluster_{cluster_number}"
                        f"_frame_{frame:04d}"
                    )

                    save_image(
                        directory / f"{stem}_overlay.png",
                        overlay,
                    )

                    save_image(
                        directory / f"{stem}_crop.png",
                        crop,
                    )

                    items.append((case, crop))
                    completed += 1

                    print(
                        stem,
                        f"confidence={case['confidence']:.3f}",
                        f"error={case['error_px']:.1f}px",
                    )

        finally:
            cap.release()

        assert completed == len(group)

        items.sort(
            key=lambda item: (
                item[0]["cluster_id"],
                item[0]["selection_reason"],
            )
        )

        save_image(
            OUT / f"{rally}_contact_sheet.png",
            contact_sheet(items),
        )

        print("Visual examples:", completed)

    cases.to_csv(
        OUT / "selected_examples.csv",
        index=False,
        mode="x",
    )

    report = {
        "phase": "12.8.5",
        "crop_radius_px": CROP_RADIUS,
        "cluster_count": len(summary),
        "examples": len(cases),
        "inference_performed": False,
        "ground_truth_used_for_visual_diagnostics_only": True,
        "production_changed": False,
        "cluster_manifest_sha256": fingerprint(
            CLUSTERS / "cluster_manifest.json"
        ),
        "output_sha256": {
            str(p.relative_to(OUT)): fingerprint(p)
            for p in sorted(OUT.rglob("*"))
            if p.is_file()
        },
    }

    with (OUT / "visual_manifest.json").open("x") as f:
        json.dump(report, f, indent=2)

    print("\nVISUAL DIAGNOSTICS COMPLETE")
    print("Clusters:", len(summary))
    print("Examples:", len(cases))
    print("Saved:", OUT)
    print("No YOLO inference performed.")
    print("Original footage and predictions preserved.")


if __name__ == "__main__":
    main()
