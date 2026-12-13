"""Conservative, offline detection of bounded bursts of false ball observations."""

import numpy as np
import pandas as pd


def remove_ball_outliers_burst(
    df,
    max_burst=5,
    min_deviation=40.0,
    agreement_px=20.0,
    noise_multiplier=6.0
):
    """Flag suspect observations using two independent local motion fits.

    One sorted trajectory per call; frame units and pixel coordinates.
    Never fills gaps or changes valid coordinates unless rejected.
    """

    if (
        max_burst < 1
        or min_deviation <= 0
        or agreement_px <= 0
        or noise_multiplier <= 0
    ):
        raise ValueError("Detection parameters must be positive")

    out = df.copy()
    cols = ["ball_x", "ball_y"]

    frames = out["frame"].to_numpy(dtype=float)

    if (
        not np.isfinite(frames).all()
        or np.any(np.diff(frames) <= 0)
        or np.any(frames != np.floor(frames))
    ):
        raise ValueError("Expected strictly increasing integer frames")

    if (
        "match_id" in out
        and out["match_id"].nunique(dropna=False) > 1
    ):
        raise ValueError("Expected one match per call")

    xy = out[cols].to_numpy(
        dtype=float, na_value=np.nan
    )

    valid = np.isfinite(xy).all(axis=1)
    rejected = np.zeros(len(out), dtype=bool)

    if "outlier" in out:
        rejected |= out["outlier"].fillna(False).to_numpy(
            dtype=bool
        )

    valid &= ~rejected

    candidates = []
    k = 3

    def fit(indices, target):

        t = frames[indices] - frames[indices[0]]

        design = np.column_stack(
            (np.ones(k), t)
        )

        beta = np.linalg.lstsq(
            design, xy[indices], rcond=None
        )[0]

        residual = np.linalg.norm(
            xy[indices] - design @ beta,
            axis=1
        )

        pred = beta[0] + (
            frames[target] - frames[indices[0]]
        )[:, None] * beta[1]

        return pred, float(np.max(residual))

    for start in range(k, len(out) - k):

        max_length = min(
            max_burst, len(out) - k - start
        )

        for length in range(1, max_length + 1):

            end = start + length

            window = np.arange(
                start - k, end + k
            )

            if (
                not valid[window].all()
                or not np.all(
                    np.diff(frames[window]) == 1
                )
            ):
                continue

            target = np.arange(start, end)

            left, nl = fit(window[:k], target)
            right, nr = fit(window[-k:], target)

            noise = max(nl, nr)

            # Reject unreliable anchor models.
            if noise > agreement_px / 2:
                continue

            agreement = np.linalg.norm(
                left - right, axis=1
            )

            if np.any(agreement > agreement_px):
                continue

            dl = np.linalg.norm(
                xy[target] - left, axis=1
            )

            dr = np.linalg.norm(
                xy[target] - right, axis=1
            )

            threshold = max(
                min_deviation,
                noise_multiplier * noise
            )

            evidence = np.minimum(dl, dr) / threshold

            if np.all(evidence > 1):
                candidates.append(
                    (
                        float(evidence.min()),
                        start,
                        end
                    )
                )

    # Process strongest candidates first.
    # Never reuse rejected points as anchors.
    used = np.zeros(len(out), dtype=bool)

    for _, start, end in sorted(
        candidates, reverse=True
    ):

        window = slice(start - k, end + k)

        if (
            rejected[window].any()
            or used[start:end].any()
        ):
            continue

        rejected[start:end] = True
        used[window] = True

    out["outlier"] = rejected

    out.loc[rejected, cols] = np.nan

    return out
