"""Offline Rauch–Tung–Striebel ball reconstruction in image pixels."""

import numpy as np

XY = ["ball_x", "ball_y"]


def _smooth_segment(xy, observed, measurement_std, acceleration_std):
    """Run forward filtering and backward smoothing."""

    n = len(xy)
    I = np.eye(4)

    F = np.array([
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ], dtype=float)

    H = I[:2]

    G = np.vstack((
        0.5 * np.eye(2),
        np.eye(2)
    ))

    Q = acceleration_std**2 * (G @ G.T)
    R = measurement_std**2 * np.eye(2)

    # Store predicted and filtered states and covariances.

    xf = np.zeros((n, 4))
    xp = np.zeros((n, 4))

    Pf = np.zeros((n, 4, 4))
    Pp = np.zeros((n, 4, 4))

    xf[0] = np.r_[xy[0], 0.0, 0.0]

    Pf[0] = np.diag(
        [measurement_std**2] * 2
        + [100.0**2] * 2
    )

    xp[0], Pp[0] = xf[0], Pf[0]

    # Forward Kalman filtering.

    for i in range(1, n):

        xp[i] = F @ xf[i-1]

        Pp[i] = F @ Pf[i-1] @ F.T + Q

        xf[i], Pf[i] = xp[i], Pp[i]

        if observed[i]:

            S = H @ Pp[i] @ H.T + R

            K = np.linalg.solve(
                S, H @ Pp[i]
            ).T

            xf[i] += K @ (
                xy[i] - H @ xp[i]
            )

            A = I - K @ H

            Pf[i] = (
                A @ Pp[i] @ A.T
                + K @ R @ K.T
            )

    # Backward RTS smoothing.

    xs = xf.copy()
    Ps = Pf.copy()

    for i in range(n - 2, -1, -1):

        C = np.linalg.solve(
            Pp[i+1], F @ Pf[i]
        ).T

        xs[i] = (
            xf[i]
            + C @ (xs[i+1] - xp[i+1])
        )

        Ps[i] = (
            Pf[i]
            + C @ (Ps[i+1] - Pp[i+1]) @ C.T
        )

        Ps[i] = (Ps[i] + Ps[i].T) / 2

    variance = np.maximum(
        Ps[:, 0, 0],
        Ps[:, 1, 1]
    )

    std = np.sqrt(
        np.maximum(variance, 0.0)
    )

    return xs[:, :2], std


def kalman_smoother(
    df,
    max_gap=10,
    measurement_std=1.0,
    acceleration_std=1.0,
    max_position_std=None
):
    """Fill bounded missing runs using past and future observations."""

    if (
        not isinstance(max_gap, (int, np.integer))
        or max_gap < 1
        or not np.isfinite(measurement_std)
        or measurement_std <= 0
        or not np.isfinite(acceleration_std)
        or acceleration_std <= 0
        or (
            max_position_std is not None
            and (
                not np.isfinite(max_position_std)
                or max_position_std <= 0
            )
        )
    ):
        raise ValueError("Invalid smoother parameters")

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

    uncertainty = np.full(
        len(result), np.nan
    )

    # Break the trajectory at excessively long gaps.

    anchors = np.flatnonzero(observed)

    blocks = np.split(
        anchors,
        np.flatnonzero(
            np.diff(anchors) > max_gap + 1
        ) + 1
    )

    for block in blocks:

        if len(block) < 2:
            continue

        start = block[0]
        end = block[-1] + 1

        local_observed = observed[start:end]

        positions, std = _smooth_segment(
            xy[start:end],
            local_observed,
            measurement_std,
            acceleration_std
        )

        uncertainty[start:end] = std

        missing = np.flatnonzero(
            ~local_observed
        )

        gaps = np.split(
            missing,
            np.flatnonzero(
                np.diff(missing) != 1
            ) + 1
        )

        for gap in gaps:

            if not len(gap):
                continue

            if (
                not np.isfinite(positions[gap]).all()
                or not np.isfinite(std[gap]).all()
            ):
                continue

            if (
                max_position_std is not None
                and std[gap].max() > max_position_std
            ):
                continue

            xy[start + gap] = positions[gap]

            filled[start + gap] = True

    result[XY] = xy

    result["interpolated"] = filled

    result["usable"] = np.isfinite(xy).all(axis=1)

    result["smoother_position_std_px"] = uncertainty

    return result
