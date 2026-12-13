"""Causal constant-velocity Kalman reconstruction in image pixels."""

import numpy as np

XY = ["ball_x", "ball_y"]


def kalman_filter(
    df,
    max_gap=10,
    measurement_std=1.0,
    acceleration_std=1.0,
    max_position_std=None
):
    """Fill missing frames using past observations only.

    Velocities are in pixels/frame. Observed positions are preserved.
    The optional gate limits modeled per-axis position uncertainty.
    """

    if (
        max_gap < 1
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
        raise ValueError("Invalid Kalman parameters")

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

    xy = result[XY].to_numpy(dtype=float, copy=True)

    observed = np.isfinite(xy).all(axis=1)
    xy[~observed] = np.nan

    filled = np.zeros(len(result), dtype=bool)
    uncertainty = np.full(len(result), np.nan)

    # State: [x, y, vx, vy]

    I = np.eye(4)

    # State transition matrix.

    F = np.array([
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ], dtype=float)

    # Observation matrix.

    H = I[:2]

    # Process and measurement noise.

    G = np.vstack((
        0.5 * np.eye(2),
        np.eye(2)
    ))

    Q = acceleration_std**2 * (G @ G.T)
    R = measurement_std**2 * np.eye(2)

    state = None
    P = None

    seen = 0
    gap = 0

    for i in range(len(xy)):

        # Initialize from an actual observation.

        if state is None or (
            observed[i] and gap > max_gap
        ):

            if observed[i]:

                state = np.r_[xy[i], 0.0, 0.0]

                P = np.diag(
                    [measurement_std**2] * 2
                    + [100.0**2] * 2
                )

                seen, gap = 1, 0

                uncertainty[i] = measurement_std

            continue

        # Prediction step.

        state = F @ state
        P = F @ P @ F.T + Q

        if observed[i]:

            # Measurement update.

            innovation = xy[i] - H @ state

            S = H @ P @ H.T + R

            K = np.linalg.solve(S, H @ P).T

            state = state + K @ innovation

            # Joseph covariance update.

            A = I - K @ H

            P = A @ P @ A.T + K @ R @ K.T

            seen += 1
            gap = 0

        else:

            gap += 1

        # Calculate positional uncertainty.

        std = float(np.sqrt(
            max(0.0, P[0, 0], P[1, 1])
        ))

        uncertainty[i] = std

        # Reconstruct missing observations only.

        if (
            not observed[i]
            and seen >= 2
            and gap <= max_gap
            and (
                max_position_std is None
                or std <= max_position_std
            )
            and np.isfinite(state[:2]).all()
        ):

            xy[i] = state[:2]
            filled[i] = True

    result[XY] = xy
    result["interpolated"] = filled
    result["usable"] = np.isfinite(xy).all(axis=1)

    result["kalman_position_std_px"] = uncertainty

    return result
