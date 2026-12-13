"""Local cubic spline reconstruction using NumPy only."""

import numpy as np

XY = ["ball_x", "ball_y"]


def _spline(x, y, query):
    """Evaluate a not-a-knot cubic spline at interior points."""

    n = len(x)
    h = np.diff(x)

    A = np.zeros((n, n))
    b = np.zeros((n, 2))

    A[0, :3] = [
        -h[1],
        h[0] + h[1],
        -h[0]
    ]

    A[-1, -3:] = [
        -h[-1],
        h[-2] + h[-1],
        -h[-2]
    ]

    for i in range(1, n - 1):

        A[i, i-1:i+2] = [
            h[i-1],
            2 * (h[i-1] + h[i]),
            h[i]
        ]

        b[i] = 6 * (
            (y[i+1] - y[i]) / h[i]
            - (y[i] - y[i-1]) / h[i-1]
        )

    M = np.linalg.solve(A, b)

    j = np.searchsorted(
        x, query, side="right"
    ) - 1

    width = h[j, None]

    a = (x[j+1] - query)[:, None] / width
    c = (query - x[j])[:, None] / width

    return (
        a * y[j]
        + c * y[j+1]
        + (
            (a**3 - a) * M[j]
            + (c**3 - c) * M[j+1]
        ) * width**2 / 6
    )


def cubic_spline(
    df,
    max_gap=10,
    max_disagreement_px=3.0
):
    """Fill bounded gaps and optionally reject unstable fits."""

    if max_gap < 1 or (
        max_disagreement_px is not None
        and (
            not np.isfinite(max_disagreement_px)
            or max_disagreement_px < 0
        )
    ):
        raise ValueError("Invalid spline limits")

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

        # Require three observations on each side.

        if left < 2 or right + 2 >= len(xy):
            continue

        support = np.array([
            left - 2,
            left - 1,
            left,
            right,
            right + 1,
            right + 2
        ])

        if not observed[support].all():
            continue

        inner = support[1:-1]

        candidate = _spline(
            frames[support],
            xy[support],
            frames[gap]
        )

        if not np.isfinite(candidate).all():
            continue

        # Compare two independently fitted local splines.

        if max_disagreement_px is not None:

            alternative = _spline(
                frames[inner],
                xy[inner],
                frames[gap]
            )

            disagreement = np.linalg.norm(
                candidate - alternative,
                axis=1
            )

            if (
                not np.isfinite(disagreement).all()
                or disagreement.max() > max_disagreement_px
            ):
                continue

        xy[gap] = candidate
        filled[gap] = True

    result[XY] = xy
    result["interpolated"] = filled
    result["usable"] = np.isfinite(xy).all(axis=1)

    return result
