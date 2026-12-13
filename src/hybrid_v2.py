"""Noise-aware, conservative offline ball reconstruction."""

import numpy as np

from src.spline import cubic_spline
from src.kalman_smoother import kalman_smoother
from src.physics import physics_reconstruction
from src.reconstruction import adaptive_linear


XY = ["ball_x", "ball_y"]


def estimate_noise(clean, start, end, window=12):
    """Estimate per-coordinate measurement noise near a gap."""

    xy = clean[XY].to_numpy(dtype=float)
    frames = clean["frame"].to_numpy()

    differences = []

    for left, right in (
        (max(0, start-window), start),
        (end, min(len(clean), end+window))
    ):

        for i in range(left+1, right-1):

            points = xy[i-1:i+2]

            if not np.isfinite(points).all():
                continue

            if not np.all(
                np.diff(frames[i-1:i+2]) == 1
            ):
                continue

            differences.append(
                points[2] - 2*points[1] + points[0]
            )

    if len(differences) < 6:
        return np.nan

    d = np.asarray(differences)

    mad = np.median(
        np.abs(d-np.median(d, axis=0)),
        axis=0
    )

    sigma = mad / (
        0.67448975 * np.sqrt(6)
    )

    return float(np.sqrt(np.mean(sigma**2)))


def noise_group(noise):

    if not np.isfinite(noise):
        return "unknown"

    if noise < 0.75:
        return "low"

    if noise < 1.75:
        return "moderate"

    return "high"


def motion_change(xy, start, end, anchors=4):
    """Estimate velocity change across a bounded gap."""

    if (
        start < anchors
        or end+anchors > len(xy)
    ):
        return np.nan

    left = xy[start-anchors:start]
    right = xy[end:end+anchors]

    if (
        not np.isfinite(left).all()
        or not np.isfinite(right).all()
    ):
        return np.nan

    t = np.arange(anchors, dtype=float)
    t -= t.mean()

    denominator = np.sum(t**2)

    vl = t @ left / denominator
    vr = t @ right / denominator

    return float(np.linalg.norm(vr-vl))


def choose_candidate(
    candidates,
    group,
    smoother_std,
    gap_length
):
    """Select a complete candidate with sufficient corroboration."""

    available = {
        name: values
        for name, values in candidates.items()
        if np.isfinite(values).all()
    }

    if group == "unknown":
        return None, np.nan

    smoother_reliable = (
        np.isfinite(smoother_std).all()
        and smoother_std.max() <= 3.0
    )

    if group == "high":

        if gap_length > 5:
            return None, np.nan

        required = (
            "physics",
            "kalman_smoother",
            "adaptive_linear"
        )

        if not all(
            name in available
            for name in required
        ):
            return None, np.nan

        if not smoother_reliable:
            return None, np.nan

        candidate = available["physics"]

        disagreement = max(
            np.linalg.norm(
                candidate - available[name],
                axis=1
            ).max()

            for name in required[1:]
        )

        if disagreement <= 1.5:
            return "physics", float(disagreement)

        return None, np.nan

    if group == "low":

        priority = (
            "cubic_spline",
            "guarded_physics",
            "kalman_smoother",
            "adaptive_linear"
        )

        threshold = 3.0

    else:

        priority = (
            "guarded_physics",
            "adaptive_linear",
            "kalman_smoother"
        )

        threshold = 2.5

    for name in priority:

        if name not in available:
            continue

        if (
            name == "kalman_smoother"
            and not smoother_reliable
        ):
            continue

        candidate = available[name]

        disagreements = [
            np.linalg.norm(
                candidate - available[other],
                axis=1
            ).max()

            for other in priority
            if other != name
            and other in available
        ]

        if (
            disagreements
            and min(disagreements) <= threshold
        ):
            return name, float(min(disagreements))

    return None, np.nan


def hybrid_reconstruction_v2(
    df,
    max_gap=10,
    motion_gate=True
):
    """Reconstruct missing positions using noise-aware selection."""

    if (
        not isinstance(max_gap, (int, np.integer))
        or max_gap < 1
    ):
        raise ValueError("Invalid maximum gap")

    result = (
        df.copy()
        .sort_values("frame")
        .reset_index(drop=True)
    )

    frames = result["frame"].to_numpy(dtype=float)

    if (
        not np.isfinite(frames).all()
        or (frames < 0).any()
        or (frames % 1 != 0).any()
        or (np.diff(frames) != 1).any()
    ):
        raise ValueError(
            "Expected consecutive, unique integer frames"
        )

    if (
        "match_id" in result
        and result["match_id"].nunique(dropna=False) > 1
    ):
        raise ValueError("Expected a single match")

    original = result[XY].to_numpy(
        dtype=float, copy=True
    )

    observed = np.isfinite(original).all(axis=1)

    original[~observed] = np.nan

    xy = original.copy()

    n = len(result)

    filled = np.zeros(n, dtype=bool)

    method = np.where(
        observed,
        "observed",
        "unresolved"
    ).astype(object)

    reason = np.where(
        observed,
        "original_observation",
        "not_evaluated"
    ).astype(object)

    noise_values = np.full(n, np.nan)
    motion_values = np.full(n, np.nan)
    agreement = np.full(n, np.nan)

    noise_labels = np.full(
        n, "not_applicable", dtype=object
    )

    if observed.any() and (~observed).any():

        # All candidates use the same original observations.

        smoother = kalman_smoother(
            result.copy(deep=True),
            max_gap=max_gap,
            measurement_std=1.0,
            acceleration_std=1.0
        )

        predictions = {

            "cubic_spline": cubic_spline(
                result.copy(deep=True),
                max_gap=max_gap,
                max_disagreement_px=3.0
            ),

            "kalman_smoother": smoother,

            "physics": physics_reconstruction(
                result.copy(deep=True),
                max_gap=max_gap,
                max_disagreement_px=None
            ),

            "guarded_physics": physics_reconstruction(
                result.copy(deep=True),
                max_gap=max_gap,
                max_disagreement_px=3.0
            ),

            "adaptive_linear": adaptive_linear(
                result.copy(deep=True)
            )
        }

        candidates = {
            name: prediction.set_index("frame")
                .reindex(result["frame"])[XY]
                .to_numpy(dtype=float)

            for name, prediction
            in predictions.items()
        }

        std = (
            smoother.set_index("frame")
            .reindex(result["frame"])[
                "smoother_position_std_px"
            ]
            .to_numpy(dtype=float)
        )

        missing = np.flatnonzero(~observed)

        gaps = np.split(
            missing,
            np.flatnonzero(
                np.diff(missing) != 1
            ) + 1
        )

        for gap in gaps:

            start = int(gap[0])
            end = int(gap[-1])+1

            if start == 0 or end == n:
                reason[gap] = "boundary_gap"
                continue

            if len(gap) > max_gap:
                reason[gap] = "gap_too_long"
                continue

            noise = estimate_noise(
                result, start, end
            )

            group = noise_group(noise)

            noise_values[gap] = noise
            noise_labels[gap] = group

            if group == "unknown":
                reason[gap] = "unknown_noise"
                continue

            change = motion_change(
                original, start, end
            )

            motion_values[gap] = change

            # Experimental event-risk check.
            # Units: pixels per frame.

            threshold = 10.0 + 2.0*noise

            if motion_gate:

                if (
                    not np.isfinite(change)
                    and len(gap) > 3
                ):
                    reason[gap] = (
                        "insufficient_motion_anchors"
                    )
                    continue

                if (
                    np.isfinite(change)
                    and change > threshold
                ):
                    reason[gap] = (
                        "possible_abrupt_motion"
                    )
                    continue

            if group == "high" and len(gap) > 5:
                reason[gap] = "high_noise_long_gap"
                continue

            available = {
                name: positions[gap]
                for name, positions in candidates.items()
            }

            selected, disagreement = choose_candidate(
                available,
                group,
                std[gap],
                len(gap)
            )

            if selected is None:
                reason[gap] = "insufficient_agreement"
                continue

            xy[gap] = available[selected]

            filled[gap] = True
            method[gap] = selected
            agreement[gap] = disagreement
            reason[gap] = "accepted"

    result[XY] = xy

    result["interpolated"] = filled
    result["usable"] = np.isfinite(xy).all(axis=1)
    result["reconstruction_method"] = method

    result["hybrid_disagreement_px"] = agreement
    result["estimated_noise_px"] = noise_values
    result["noise_group"] = noise_labels
    result["motion_change_px_per_frame"] = motion_values
    result["reconstruction_reason"] = reason

    return result
