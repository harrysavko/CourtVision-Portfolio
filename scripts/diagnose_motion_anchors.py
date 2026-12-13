"""Phase 12.8.6: retrospective motion-anchor contamination analysis."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import run_tracking_v1 as v1


ROOT = Path("output/independent_validation")
DIAG = ROOT / "diagnostic_v1_round_001"
OUT = ROOT / "diagnostic_anchors_round_001"

RALLIES = ["independent_001", "independent_002"]

LIMIT = 10.0

PASSES = {
    "weak640": "fusion_temporal640.csv",
    "weak960": "fusion_temporal960.csv",
}

COORDS = ["ball_x", "ball_y"]


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_manifest(folder, filename, key):
    manifest = json.loads(
        (folder / filename).read_text()
    )

    for name, expected in manifest[key].items():
        if fingerprint(folder / name) != expected:
            raise ValueError(f"Artifact changed: {name}")

    return manifest


def xy(df):
    return df[COORDS].to_numpy(dtype=float)


def available(df):
    return np.isfinite(xy(df)).all(axis=1)


def error(position, truth):
    if not np.isfinite(position).all():
        return np.nan

    if not np.isfinite(truth).all():
        return np.nan

    return float(np.linalg.norm(position - truth))


def anchor_quality(frame, annotations, positions):
    status = annotations.loc[frame, "status"]

    if status == "uncertain":
        return "unscored"

    if status == "not_visible":
        return "incorrect"

    e = error(
        positions[frame],
        xy(annotations)[frame],
    )

    return "correct" if e <= LIMIT else "incorrect"


def anchor_pair_quality(left, right):
    qualities = [left, right]

    if "incorrect" in qualities:
        if qualities.count("incorrect") == 2:
            return "two_incorrect"

        return "at_least_one_incorrect"

    if "unscored" in qualities:
        return "uncertain"

    return "both_correct"


def main():
    if OUT.exists():
        raise FileExistsError(OUT)

    if fingerprint(v1.CONFIG) != v1.CONFIG_HASH:
        raise ValueError("Frozen configuration changed")

    diagnostic_manifest = verify_manifest(
        DIAG,
        "diagnostic_manifest.json",
        "output_sha256",
    )

    for name, expected in (
        diagnostic_manifest["input_sha256"].items()
    ):
        if fingerprint(Path(name)) != expected:
            raise ValueError(f"Diagnostic input changed: {name}")

    candidates = pd.read_csv(
        DIAG / "candidate_errors.csv"
    )

    availability = pd.read_csv(
        DIAG / "frame_candidate_availability.csv"
    )

    anchor_rows = []
    recovery_rows = []
    blocked_rows = []
    input_hashes = {}

    for rally in RALLIES:
        folder = ROOT / rally
        predictions = folder / "predictions_v1"

        verify_manifest(
            predictions,
            "prediction_manifest.json",
            "prediction_artifact_sha256",
        )

        annotation_path = folder / "annotations.csv"

        annotations = pd.read_csv(annotation_path)

        union = pd.read_csv(
            predictions / "fusion_union.csv"
        )

        primary = pd.read_csv(
            predictions / "primary640.csv"
        )

        combined = pd.read_csv(
            predictions / "fusion_temporal_both.csv"
        )

        n = len(annotations)

        for df in [annotations, union, primary, combined]:
            assert df["frame"].tolist() == list(range(n))

        union_xy = xy(union)
        truth_xy = xy(annotations)
        anchors = np.flatnonzero(available(union))

        pool = candidates.loc[
            candidates["rally"].eq(rally)
        ].copy()

        oracle = availability.loc[
            availability["rally"].eq(rally)
            & availability["detector"].eq("v1_union")
        ].set_index("frame")

        input_hashes[str(annotation_path)] = fingerprint(
            annotation_path
        )

        manifest_path = predictions / "prediction_manifest.json"
        input_hashes[str(manifest_path)] = fingerprint(
            manifest_path
        )

        # Evaluate the original frozen anchors.
        for frame in anchors:
            quality = anchor_quality(
                frame, annotations, union_xy
            )

            anchor_rows.append({
                "rally": rally,
                "frame": frame,
                "source": union.loc[frame, "source"],
                "status": annotations.loc[frame, "status"],
                "ball_x": union_xy[frame, 0],
                "ball_y": union_xy[frame, 1],
                "error_px": error(
                    union_xy[frame], truth_xy[frame]
                ),
                "anchor_quality": quality,
            })

            if (
                annotations.loc[frame, "status"] == "visible"
                and quality == "incorrect"
            ):
                correct_available = (
                    oracle.loc[
                        frame, "correct_candidates_10"
                    ] > 0
                )

                blocked_rows.append({
                    "rally": rally,
                    "frame": frame,
                    "source": union.loc[frame, "source"],
                    "anchor_error_px": error(
                        union_xy[frame], truth_xy[frame]
                    ),
                    "correct_alternative_available": bool(
                        correct_available
                    ),
                    "primary_observation": bool(
                        available(primary)[frame]
                    ),
                })

        for detector, filename in PASSES.items():
            saved = pd.read_csv(predictions / filename)

            detector_pool = pool.loc[
                pool["detector"].eq(detector)
            ].copy()

            # Replay only the inexpensive frozen fusion logic.
            replay_candidates = detector_pool.rename(
                columns={
                    "candidate_x": "ball_x",
                    "candidate_y": "ball_y",
                }
            )

            replay_candidates = replay_candidates.sort_values(
                ["frame", "returned_order"]
            )

            source = (
                "temporal640"
                if detector == "weak640"
                else "temporal960"
            )

            replay = v1.temporal_fill(
                union,
                replay_candidates,
                source,
            )

            v1.compare(replay, saved)

            groups = {
                frame: group
                for frame, group in detector_pool.groupby("frame")
            }

            for frame in np.flatnonzero(
                ~available(union)
            ):
                status = annotations.loc[frame, "status"]

                group = groups.get(
                    frame,
                    detector_pool.iloc[:0],
                )

                accepted = bool(available(saved)[frame])

                row = {
                    "rally": rally,
                    "detector": detector,
                    "frame": frame,
                    "status": status,
                    "accepted": accepted,
                    "selected_in_combined": (
                        combined.loc[frame, "source"] == source
                    ),
                    "candidate_count": len(group),
                    "correct_candidates": int(
                        group["correct_10"].sum()
                    ),
                    "left_anchor": np.nan,
                    "right_anchor": np.nan,
                    "anchor_pair_quality": "unavailable",
                    "expected_location_error_px": np.nan,
                    "best_correct_residual_px": np.nan,
                    "selected_error_px": error(
                        xy(saved)[frame], truth_xy[frame]
                    ),
                    "reason": "",
                }

                insertion = np.searchsorted(
                    anchors, frame
                )

                if (
                    insertion == 0
                    or insertion == len(anchors)
                ):
                    row["reason"] = "missing_bidirectional_anchor"
                    recovery_rows.append(row)
                    continue

                left = int(anchors[insertion - 1])
                right = int(anchors[insertion])

                row["left_anchor"] = left
                row["right_anchor"] = right

                row["anchor_pair_quality"] = (
                    anchor_pair_quality(
                        anchor_quality(
                            left, annotations, union_xy
                        ),
                        anchor_quality(
                            right, annotations, union_xy
                        ),
                    )
                )

                if (
                    frame - left > v1.MAX_ANCHOR_DISTANCE
                    or right - frame > v1.MAX_ANCHOR_DISTANCE
                ):
                    row["reason"] = "anchor_too_far"
                    recovery_rows.append(row)
                    continue

                alpha = (frame - left) / (right - left)

                expected = (
                    union_xy[left]
                    + alpha * (
                        union_xy[right] - union_xy[left]
                    )
                )

                row["expected_location_error_px"] = error(
                    expected, truth_xy[frame]
                )

                if group.empty:
                    row["reason"] = "no_candidates"
                    recovery_rows.append(row)
                    continue

                positions = group[[
                    "candidate_x", "candidate_y"
                ]].to_numpy(dtype=float)

                residuals = np.linalg.norm(
                    positions - expected, axis=1
                )

                order = np.argsort(residuals)

                correct_mask = (
                    group["correct_10"].to_numpy(dtype=bool)
                )

                if correct_mask.any():
                    row["best_correct_residual_px"] = (
                        float(residuals[correct_mask].min())
                    )

                if residuals[order[0]] > v1.GATE_PX:
                    reason = "motion_gate_rejection"

                elif (
                    len(order) > 1
                    and residuals[order[1]]
                    - residuals[order[0]]
                    < v1.AMBIGUITY_MARGIN_PX
                ):
                    reason = "ambiguity_rejection"

                elif status != "visible":
                    reason = "accepted_unscored_or_invisible"

                elif row["selected_error_px"] <= LIMIT:
                    reason = "accepted_correct"

                else:
                    reason = "accepted_incorrect"

                row["reason"] = reason

                assert accepted == reason.startswith(
                    "accepted_"
                ), (rally, detector, frame, reason)

                recovery_rows.append(row)

        print(rally, ": frozen temporal replay passed")

    anchor_df = pd.DataFrame(anchor_rows)
    recovery_df = pd.DataFrame(recovery_rows)
    blocked_df = pd.DataFrame(blocked_rows)

    anchor_summary = (
        anchor_df.groupby([
            "rally", "source", "anchor_quality"
        ])
        .size()
        .rename("frames")
        .reset_index()
    )

    accepted = recovery_df.loc[
        recovery_df["accepted"]
        & recovery_df["status"].eq("visible")
    ].copy()

    recovery_summary = (
        accepted.groupby([
            "rally",
            "detector",
            "anchor_pair_quality",
            "reason",
        ])
        .size()
        .rename("frames")
        .reset_index()
    )

    selected = accepted.loc[
        accepted["selected_in_combined"]
    ]

    combined_summary = (
        selected.groupby([
            "rally",
            "anchor_pair_quality",
            "reason",
        ])
        .size()
        .rename("frames")
        .reset_index()
    )

    missed = recovery_df.loc[
        ~recovery_df["accepted"]
        & recovery_df["status"].eq("visible")
        & recovery_df["correct_candidates"].gt(0)
    ].copy()

    missed["correct_outside_motion_gate"] = (
        missed["best_correct_residual_px"].gt(
            v1.GATE_PX
        )
    )

    missed_summary = (
        missed.groupby([
            "rally",
            "detector",
            "anchor_pair_quality",
            "reason",
            "correct_outside_motion_gate",
        ])
        .size()
        .rename("frames")
        .reset_index()
    )

    blocked_summary = (
        blocked_df.groupby([
            "rally",
            "source",
            "correct_alternative_available",
        ])
        .size()
        .rename("frames")
        .reset_index()
    )

    OUT.mkdir(parents=True, exist_ok=False)

    tables = {
        "anchor_details.csv": anchor_df,
        "anchor_summary.csv": anchor_summary,
        "recovery_details.csv": recovery_df,
        "recovery_summary.csv": recovery_summary,
        "combined_recovery_summary.csv": combined_summary,
        "missed_correct_candidates.csv": missed,
        "missed_correct_summary.csv": missed_summary,
        "blocked_alternatives.csv": blocked_df,
        "blocked_alternatives_summary.csv": blocked_summary,
    }

    for name, df in tables.items():
        df.to_csv(
            OUT / name,
            index=False,
            mode="x",
        )

    report = {
        "phase": "12.8.6",
        "configuration_sha256": v1.CONFIG_HASH,
        "ground_truth_used_for_diagnostics_only": True,
        "frozen_temporal_replay_passed": True,
        "yolo_inference_performed": False,
        "production_changed": False,
        "input_sha256": input_hashes,
        "diagnostic_manifest_sha256": fingerprint(
            DIAG / "diagnostic_manifest.json"
        ),
        "output_sha256": {
            name: fingerprint(OUT / name)
            for name in tables
        },
    }

    with (OUT / "anchor_manifest.json").open("x") as f:
        json.dump(report, f, indent=2)

    reports = [
        ("FROZEN ANCHOR QUALITY", anchor_summary),
        ("BLOCKED CORRECT ALTERNATIVES", blocked_summary),
        ("TEMPORAL RECOVERY QUALITY", recovery_summary),
        ("COMBINED SELECTED RECOVERIES", combined_summary),
        ("MISSED CORRECT TEMPORAL CANDIDATES", missed_summary),
    ]

    for title, df in reports:
        print(f"\n===== {title} =====")
        print(df.to_string(index=False))

    print("\n===== TOTALS =====")
    print("Frozen anchors:", len(anchor_df))

    print(
        "Incorrect anchors:",
        int(anchor_df["anchor_quality"].eq("incorrect").sum())
    )

    print(
        "Incorrect anchors with correct alternatives:",
        int(
            blocked_df[
                "correct_alternative_available"
            ].sum()
        )
    )

    print("Selected visible temporal recoveries:", len(selected))

    print(
        "Incorrect selected temporal recoveries:",
        int(selected["reason"].eq("accepted_incorrect").sum())
    )

    print(
        "Rejected pass-frame opportunities with correct candidates:",
        len(missed)
    )

    print("Saved:", OUT)
    print("No new YOLO inference performed.")
    print("No original results modified.")


if __name__ == "__main__":
    main()
