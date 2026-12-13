"""Hybrid V2 with conservative hidden-event reconstruction."""

import numpy as np

from src.hybrid_v2 import hybrid_reconstruction_v2
from src.piecewise import fit_event_model


XY = ["ball_x", "ball_y"]


def hybrid_reconstruction_v3(df, max_gap=10):

    original = (
        df.copy()
        .sort_values("frame")
        .reset_index(drop=True)
    )

    result = hybrid_reconstruction_v2(
        original,
        max_gap=max_gap
    )

    # Always use original observations as anchors.
    xy = original[XY].to_numpy(
        dtype=float, copy=True
    )

    xy[~np.isfinite(xy).all(axis=1)] = np.nan

    result["estimated_event_frame"] = np.nan
    result["event_velocity_change"] = np.nan
    result["event_uncertainty_px"] = np.nan

    result["event_reconstruction_status"] = (
        "not_applicable"
    )

    eligible = (
        result["reconstruction_reason"]
        .eq("possible_abrupt_motion")
        .to_numpy()
    )

    indices = np.flatnonzero(eligible)

    if not len(indices):
        return result

    gaps = np.split(
        indices,
        np.flatnonzero(
            np.diff(indices) != 1
        ) + 1
    )

    first_frame = float(
        original["frame"].iloc[0]
    )

    for gap in gaps:

        start = int(gap[0])
        end = int(gap[-1]) + 1

        noise = float(
            result.loc[start, "estimated_noise_px"]
        )

        result.loc[
            gap,
            "event_reconstruction_status"
        ] = "insufficient_evidence"

        event = fit_event_model(
            xy,
            start,
            end,
            noise,
            max_gap=max_gap
        )

        if event is None:
            continue

        result.loc[gap, XY] = event["prediction"]

        result.loc[gap, "usable"] = True

        result.loc[gap, "interpolated"] = True

        result.loc[
            gap,
            "reconstruction_method"
        ] = "piecewise_event"

        result.loc[
            gap,
            "reconstruction_reason"
        ] = "accepted_event"

        result.loc[
            gap,
            "hybrid_disagreement_px"
        ] = event["disagreement"]

        result.loc[
            gap,
            "estimated_event_frame"
        ] = first_frame + event["event_frame"]

        result.loc[
            gap,
            "event_velocity_change"
        ] = event["velocity_change"]

        result.loc[
            gap,
            "event_uncertainty_px"
        ] = event["uncertainty"]

        result.loc[
            gap,
            "event_reconstruction_status"
        ] = "accepted"

    return result
