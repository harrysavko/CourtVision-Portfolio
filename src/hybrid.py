"""Conservative offline reconstruction with cross-model agreement."""

import numpy as np

from src.spline import cubic_spline
from src.kalman_smoother import kalman_smoother
from src.physics import physics_reconstruction

XY = ["ball_x", "ball_y"]


def hybrid_reconstruction(
    df,
    max_gap=10,
    max_agreement_px=3.0
):
    """Prefer guarded splines and require cross-model agreement."""

    if (
        not isinstance(max_gap, (int, np.integer))
        or max_gap < 1
        or not np.isfinite(max_agreement_px)
        or max_agreement_px < 0
    ):
        raise ValueError("Invalid hybrid parameters")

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

    method = np.where(
        observed,
        "observed",
        "unresolved"
    ).astype(object)

    agreement = np.full(len(result), np.nan)

    if observed.any() and (~observed).any():

        # Generate all candidates from original observations.

        spline = cubic_spline(
            result,
            max_gap=max_gap,
            max_disagreement_px=3.0
        )

        smoother = kalman_smoother(
            result,
            max_gap=max_gap,
            measurement_std=1.0,
            acceleration_std=1.0
        )

        physics = physics_reconstruction(
            result,
            max_gap=max_gap,
            max_disagreement_px=3.0
        )

        # Ordered by experimental selection priority.

        candidates = {
            "cubic_spline":
                spline[XY].to_numpy(dtype=float),

            "kalman_smoother":
                smoother[XY].to_numpy(dtype=float),

            "physics":
                physics[XY].to_numpy(dtype=float)
        }

        std = smoother[
            "smoother_position_std_px"
        ].to_numpy(dtype=float)

        missing = np.flatnonzero(~observed)

        gaps = np.split(
            missing,
            np.flatnonzero(np.diff(missing) != 1) + 1
        )

        for gap in gaps:

            # Reject excessively long or unbounded gaps.

            if (
                len(gap) > max_gap
                or gap[0] == 0
                or gap[-1] == len(xy) - 1
            ):
                continue

            # Require a complete prediction of the gap.

            available = {
                name: pos[gap]
                for name, pos in candidates.items()
                if np.isfinite(pos[gap]).all()
            }

            for name, candidate in available.items():

                # An uncertain smoother may corroborate
                # another model but cannot win selection.

                if name == "kalman_smoother" and (
                    not np.isfinite(std[gap]).all()
                    or std[gap].max() > 3.0
                ):
                    continue

                differences = [
                    np.linalg.norm(
                        candidate - other,
                        axis=1
                    ).max()

                    for other_name, other
                    in available.items()

                    if other_name != name
                ]

                # Require agreement with another model
                # across every frame in the gap.

                if (
                    not differences
                    or min(differences) > max_agreement_px
                ):
                    continue

                xy[gap] = candidate

                filled[gap] = True

                method[gap] = name

                agreement[gap] = min(differences)

                break

    result[XY] = xy

    result["interpolated"] = filled

    result["usable"] = np.isfinite(xy).all(axis=1)

    result["reconstruction_method"] = method

    result["hybrid_disagreement_px"] = agreement

    return result
