"""Phase 12.8.4: persistent false-detection diagnostics.

Retrospective analysis only.
No inference, model loading or production changes.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("output/independent_validation")
SOURCE = ROOT / "diagnostic_v1_round_001"
OUT = ROOT / "diagnostic_clusters_round_001"

RADIUS_PX = 8.0
MIN_FRAMES = 5
ERROR_THRESHOLD = 10.0

METHODS = [
    "primary",
    "fused",
    "gap_aware",
    "tracking_v1",
]


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def longest_run(frames):
    frames = np.sort(np.unique(frames))

    if len(frames) == 0:
        return 0

    breaks = np.flatnonzero(np.diff(frames) != 1) + 1
    runs = np.split(frames, breaks)

    return max(map(len, runs))


def distances(points, center):
    return np.linalg.norm(
        points - center, axis=1
    )


def find_clusters(df):
    """Greedy fixed-radius spatial clustering.

    Prioritizes distinct-frame support rather than
    raw candidate count. Avoids transitive chaining.
    """

    remaining = df.reset_index(drop=True).copy()
    clusters = []

    while not remaining.empty:
        xy = remaining[[
            "candidate_x", "candidate_y"
        ]].to_numpy(dtype=float)

        frames = remaining["frame"].to_numpy()

        delta = xy[:, None, :] - xy[None, :, :]

        near = (
            np.linalg.norm(delta, axis=2)
            <= RADIUS_PX
        )

        support = np.array([
            len(np.unique(frames[mask]))
            for mask in near
        ])

        best = int(np.argmax(support))

        if support[best] < MIN_FRAMES:
            break

        center = xy[best].copy()
        members = near[best]

        cluster = remaining.loc[members].copy()

        clusters.append((center, cluster))

        remaining = remaining.loc[
            ~members
        ].reset_index(drop=True)

    return clusters


def verify_inputs():
    manifest_path = SOURCE / "diagnostic_manifest.json"

    manifest = json.loads(manifest_path.read_text())

    for name, expected in (
        manifest["output_sha256"].items()
    ):
        path = SOURCE / name

        if fingerprint(path) != expected:
            raise ValueError(
                f"Diagnostic artifact changed: {path}"
            )

    for name, expected in (
        manifest["input_sha256"].items()
    ):
        path = Path(name)

        if fingerprint(path) != expected:
            raise ValueError(
                f"Original diagnostic input changed: {path}"
            )

    print("Diagnostic fingerprints: VERIFIED")

    return manifest


def main():
    if OUT.exists():
        raise FileExistsError(OUT)

    verify_inputs()

    candidates = pd.read_csv(
        SOURCE / "candidate_errors.csv"
    )

    predictions = pd.read_csv(
        SOURCE / "prediction_failure_details.csv"
    )

    visible = candidates.loc[
        candidates["status"].eq("visible")
    ].copy()

    false = visible.loc[
        visible["error_px"].gt(ERROR_THRESHOLD)
    ].copy()

    correct = visible.loc[
        visible["error_px"].le(ERROR_THRESHOLD)
    ].copy()

    summaries = []
    members = []
    impacts = []
    assigned_predictions = []

    for rally, rally_false in false.groupby("rally"):
        print(f"\n===== {rally} =====")

        rally_all = candidates.loc[
            candidates["rally"].eq(rally)
        ]

        rally_correct = correct.loc[
            correct["rally"].eq(rally)
        ]

        # Analyze both pooled and detector-specific locations.
        scopes = [
            ("all_passes", rally_false)
        ]

        scopes.extend(
            (name, group)
            for name, group in rally_false.groupby(
                "detector"
            )
        )

        rally_predictions = predictions.loc[
            predictions["rally"].eq(rally)
            & predictions["method"].isin(METHODS)
            & predictions["status"].eq("visible")
            & predictions["error_px"].gt(ERROR_THRESHOLD)
        ].copy()

        for scope, group in scopes:
            group = group.sort_values([
                "frame", "detector", "returned_order"
            ])

            found = find_clusters(group)

            print(f"{scope}: {len(found)} clusters")

            for i, (center, cluster) in enumerate(found, 1):
                cluster_id = f"{rally}_{scope}_{i:03d}"

                x, y = map(float, center)

                frame_count = cluster["frame"].nunique()

                detector_counts = (
                    cluster.groupby("detector")["frame"]
                    .nunique()
                    .to_dict()
                )

                correct_dist = distances(
                    rally_correct[[
                        "candidate_x", "candidate_y"
                    ]].to_numpy(dtype=float),
                    center,
                )

                nearby_correct = rally_correct.loc[
                    correct_dist <= RADIUS_PX
                ]

                all_dist = distances(
                    rally_all[[
                        "candidate_x", "candidate_y"
                    ]].to_numpy(dtype=float),
                    center,
                )

                nearby_all = rally_all.loc[
                    all_dist <= RADIUS_PX
                ]

                truth_dist = np.hypot(
                    cluster["truth_x"] - x,
                    cluster["truth_y"] - y,
                )

                summary = {
                    "rally": rally,
                    "scope": scope,
                    "cluster_id": cluster_id,
                    "center_x": x,
                    "center_y": y,
                    "false_candidate_rows": len(cluster),
                    "distinct_false_frames": frame_count,
                    "first_frame": int(
                        cluster["frame"].min()
                    ),
                    "last_frame": int(
                        cluster["frame"].max()
                    ),
                    "longest_consecutive_run": longest_run(
                        cluster["frame"]
                    ),
                    "median_confidence": cluster[
                        "confidence"
                    ].median(),
                    "maximum_confidence": cluster[
                        "confidence"
                    ].max(),
                    "median_error_px": cluster[
                        "error_px"
                    ].median(),
                    "median_box_width": cluster[
                        "box_width"
                    ].median(),
                    "median_box_height": cluster[
                        "box_height"
                    ].median(),
                    "coordinate_std_x": cluster[
                        "candidate_x"
                    ].std(ddof=0),
                    "coordinate_std_y": cluster[
                        "candidate_y"
                    ].std(ddof=0),
                    "minimum_truth_distance_px": (
                        truth_dist.min()
                    ),
                    "nearby_correct_candidate_rows": len(
                        nearby_correct
                    ),
                    "nearby_correct_frames": (
                        nearby_correct["frame"].nunique()
                    ),
                    "nearby_uncertain_frames": nearby_all.loc[
                        nearby_all["status"].eq("uncertain"),
                        "frame",
                    ].nunique(),
                    "detector_frame_support": json.dumps({
                        str(k): int(v)
                        for k, v in detector_counts.items()
                    }),
                }

                summaries.append(summary)

                tagged = cluster.copy()
                tagged["cluster_id"] = cluster_id
                tagged["scope"] = scope

                members.append(tagged)

                # Count wrong predictions near each pooled cluster.
                if scope != "all_passes":
                    continue

                pred_dist = distances(
                    rally_predictions[[
                        "prediction_x", "prediction_y"
                    ]].to_numpy(dtype=float),
                    center,
                )

                nearby_predictions = rally_predictions.loc[
                    pred_dist <= RADIUS_PX
                ].copy()

                nearby_predictions["cluster_id"] = cluster_id

                assigned_predictions.append(
                    nearby_predictions
                )

                for method in METHODS:
                    subset = nearby_predictions.loc[
                        nearby_predictions["method"].eq(
                            method
                        )
                    ]

                    impacts.append({
                        "rally": rally,
                        "cluster_id": cluster_id,
                        "center_x": x,
                        "center_y": y,
                        "method": method,
                        "incorrect_predictions_near_cluster": (
                            len(subset)
                        ),
                        "incorrect_with_correct_candidate": int(
                            subset[
                                "correct_candidates_10"
                            ].gt(0).sum()
                        ),
                    })

    summary_df = pd.DataFrame(summaries)

    if summary_df.empty:
        print("No qualifying persistent clusters.")
        return

    member_df = pd.concat(
        members, ignore_index=True
    )

    impact_df = pd.DataFrame(impacts)

    assigned_df = (
        pd.concat(
            assigned_predictions, ignore_index=True
        )
        if assigned_predictions
        else pd.DataFrame(columns=[
            "rally", "method", "frame"
        ])
    )

    coverage_rows = []

    for (rally, method), group in predictions.loc[
        predictions["method"].isin(METHODS)
        & predictions["status"].eq("visible")
        & predictions["error_px"].gt(ERROR_THRESHOLD)
    ].groupby(["rally", "method"]):

        selected = assigned_df.loc[
            assigned_df["rally"].eq(rally)
            & assigned_df["method"].eq(method)
        ]

        # Deduplicate overlapping cluster memberships.
        explained = selected["frame"].nunique()

        coverage_rows.append({
            "rally": rally,
            "method": method,
            "total_incorrect_visible": len(group),
            "incorrect_near_persistent_clusters": explained,
            "incorrect_outside_clusters": (
                len(group) - explained
            ),
            "cluster_association_pct": (
                100 * explained / len(group)
            ),
        })

    coverage_df = pd.DataFrame(coverage_rows)

    summary_df = summary_df.sort_values(
        ["rally", "scope", "distinct_false_frames"],
        ascending=[True, True, False],
    )

    OUT.mkdir(parents=True, exist_ok=False)

    tables = {
        "cluster_summary.csv": summary_df,
        "cluster_members.csv": member_df,
        "cluster_prediction_impact.csv": impact_df,
        "cluster_prediction_matches.csv": assigned_df,
        "cluster_error_coverage.csv": coverage_df,
    }

    for name, df in tables.items():
        df.to_csv(
            OUT / name, index=False, mode="x"
        )

    report = {
        "phase": "12.8.4",
        "radius_px": RADIUS_PX,
        "minimum_distinct_frames": MIN_FRAMES,
        "incorrect_threshold_px": ERROR_THRESHOLD,
        "algorithm": "greedy_fixed_radius",
        "ground_truth_used_for_diagnostics_only": True,
        "inference_performed": False,
        "production_changed": False,
        "input_manifest_sha256": fingerprint(
            SOURCE / "diagnostic_manifest.json"
        ),
        "output_sha256": {
            name: fingerprint(OUT / name)
            for name in tables
        },
    }

    with (OUT / "cluster_manifest.json").open("x") as f:
        json.dump(report, f, indent=2)

    cols = [
        "rally",
        "scope",
        "center_x",
        "center_y",
        "distinct_false_frames",
        "longest_consecutive_run",
        "median_confidence",
        "maximum_confidence",
        "median_error_px",
        "nearby_correct_frames",
    ]

    print("\n===== PERSISTENT FALSE CLUSTERS =====")
    print(
        summary_df[cols]
        .round(3)
        .to_string(index=False)
    )

    print("\n===== CLUSTER IMPACT ON PREDICTIONS =====")
    print(
        impact_df.loc[
            impact_df["incorrect_predictions_near_cluster"].gt(0)
        ].round(3).to_string(index=False)
    )

    print("\n===== PERCENTAGE OF ERRORS NEAR CLUSTERS =====")
    print(coverage_df.round(3).to_string(index=False))

    print("\n===== TOTALS =====")
    print("Cached candidates:", len(candidates))
    print("Incorrect visible candidate rows:", len(false))
    print("Correct visible candidate rows:", len(correct))

    print(
        "Pooled persistent clusters:",
        int(summary_df["scope"].eq("all_passes").sum())
    )

    print("Saved:", OUT)
    print("No new inference performed.")
    print("No previous results modified.")


if __name__ == "__main__":
    main()
