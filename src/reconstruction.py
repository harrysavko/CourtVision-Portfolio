
"""Experimental ball reconstruction methods, separate from the ETL."""

import numpy as np

XY = ["ball_x", "ball_y"]


def adaptive_linear(df, max_gap=10, max_deviation_px=3.0):
    """Fill bounded gaps only when local motion supports a straight line."""

    if (
        max_gap < 1
        or not np.isfinite(max_deviation_px)
        or max_deviation_px < 0
    ):
        raise ValueError("Invalid interpolation limits")

    result = df.copy().sort_values("frame").reset_index(drop=True)
    frames = result["frame"].to_numpy(dtype=float)

    if (
        not np.isfinite(frames).all()
        or (frames % 1 != 0).any()
        or (frames < 0).any()
        or (np.diff(frames) != 1).any()
    ):
        raise ValueError("Expected consecutive, unique integer frames")

    if "match_id" in result and result["match_id"].nunique() > 1:
        raise ValueError("Expected a single match")

    xy = result[XY].to_numpy(dtype=float, copy=True)

    observed = np.isfinite(xy).all(axis=1)
    xy[~observed] = np.nan

    filled = np.zeros(len(result), dtype=bool)

    # Identify consecutive groups of missing frames.

    missing = np.flatnonzero(~observed)

    gaps = np.split(
        missing,
        np.flatnonzero(np.diff(missing) != 1) + 1
    )

    for gap in gaps:

        if not len(gap) or len(gap) > max_gap:
            continue

        left = gap[0] - 1
        right = gap[-1] + 1

        # Require two observed positions on each side.

        if left < 1 or right + 1 >= len(xy):
            continue

        if not observed[
            [left - 1, left, right, right + 1]
        ].all():
            continue

        span = frames[right] - frames[left]

        # Estimate incoming and outgoing velocities.

        v_left = xy[left] - xy[left - 1]
        v_right = xy[right + 1] - xy[right]

        chord = (xy[right] - xy[left]) / span

        # Calculate candidate linear positions.

        t = (
            (frames[gap] - frames[left]) / span
        )[:, None]

        linear = xy[left] + t * (xy[right] - xy[left])

        # Estimate disagreement with a velocity-informed
        # cubic Hermite trajectory.

        h10 = t**3 - 2*t**2 + t
        h11 = t**3 - t**2

        deviation = span * (
            h10 * (v_left - chord)
            + h11 * (v_right - chord)
        )

        max_deviation = np.linalg.norm(
            deviation, axis=1
        ).max()

        # Reject the entire gap if estimated disagreement
        # exceeds the allowed threshold.

        if max_deviation > max_deviation_px:
            continue

        xy[gap] = linear
        filled[gap] = True

    result[XY] = xy
    result["interpolated"] = filled
    result["usable"] = np.isfinite(xy).all(axis=1)

    return result
