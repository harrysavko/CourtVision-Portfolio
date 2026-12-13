"""Local constant-acceleration reconstruction in image coordinates."""

import numpy as np

XY = ["ball_x", "ball_y"]


def _fit_quadratic(frames, positions, query):
    """Fit x(t) and y(t) jointly by least squares."""

    center = (frames[0] + frames[-1]) / 2
    scale = (frames[-1] - frames[0]) / 2

    def design(t):

        u = (t - center) / scale

        return np.column_stack((
            np.ones(len(u)),
            u,
            u**2
        ))

    A = design(frames)

    coefficients = np.linalg.lstsq(
        A,
        positions,
        rcond=None
    )[0]

    residual = np.linalg.norm(
        A @ coefficients - positions,
        axis=1
    )

    return (
        design(query) @ coefficients,
        residual.max()
    )


def physics_reconstruction(
    df,
    max_gap=10,
    max_disagreement_px=3.0
):
    """Fill bounded gaps using a constant-acceleration model."""

    if (
        not isinstance(max_gap, (int, np.integer))
        or max_gap < 1
        or (
            max_disagreement_px is not None
            and (
                not np.isfinite(max_disagreement_px)
                or max_disagreement_px < 0
            )
        )
    ):
        raise ValueError("Invalid physics parameters")

    result = df.copy().sort_values(
        "frame"
    ).reset_index(drop=True)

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
        and result["match_id"].nunique() > 1
    ):
        raise ValueError("Expected a single match")

    xy = result[XY].to_numpy(
        dtype=float, copy=True
    )

    observed = np.isfinite(xy).all(axis=1)

    xy[~observed] = np.nan

    filled = np.zeros(len(result), dtype=bool)

    diagnostics = np.full(len(result), np.nan)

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

        # Require four observed positions on each side.

        if left < 3 or right + 3 >= len(xy):
            continue

        support = np.r_[
            left-3:left+1,
            right:right+4
        ]

        if not observed[support].all():
            continue

        # Fit the primary constant-acceleration model.

        candidate, residual = _fit_quadratic(
            frames[support],
            xy[support],
            frames[gap]
        )

        # Fit a second model using fewer observations.

        inner = support[1:-1]

        alternative, _ = _fit_quadratic(
            frames[inner],
            xy[inner],
            frames[gap]
        )

        disagreement = np.linalg.norm(
            candidate - alternative,
            axis=1
        )

        if (
            not np.isfinite(candidate).all()
            or not np.isfinite(disagreement).all()
            or not np.isfinite(residual)
        ):
            continue

        score = max(
            float(residual),
            float(disagreement.max())
        )

        diagnostics[gap] = score

        # Reject inconsistent trajectory estimates.

        if (
            max_disagreement_px is not None
            and score > max_disagreement_px
        ):
            continue

        xy[gap] = candidate

        filled[gap] = True

    result[XY] = xy

    result["interpolated"] = filled

    result["usable"] = np.isfinite(xy).all(axis=1)

    result["physics_consistency_px"] = diagnostics

    return result
