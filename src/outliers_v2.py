"""Gap-aware, uncertainty-guarded ball outlier detection."""

import numpy as np

from src.outliers import remove_ball_outliers_burst


XY = ["ball_x", "ball_y"]


def predict_motion(xy, indices, target):
    """Fit local constant velocity and estimate prediction uncertainty."""

    t = indices.astype(float)
    center = t.mean()
    t -= center

    design = np.column_stack([
        np.ones(len(t)), t
    ])

    beta = np.linalg.lstsq(
        design, xy[indices], rcond=None
    )[0]

    residuals = xy[indices] - design @ beta

    residual_max = np.linalg.norm(
        residuals, axis=1
    ).max()

    sigma = max(
        0.75,
        float(np.sqrt(
            np.sum(residuals**2)
            / (2*(len(t)-2))
        ))
    )

    future = target.astype(float)-center

    prediction = (
        beta[0] + future[:, None]*beta[1]
    )

    # Approximate radial prediction uncertainty.
    uncertainty = sigma*np.sqrt(
        2*(
            1
            + 1/len(t)
            + future**2/np.sum(t**2)
        )
    )

    return prediction, uncertainty, residual_max


def find_anchors(
    valid, start, end,
    anchors=4, max_bridge=6
):
    """Locate contiguous observed anchors beyond nearby gaps."""

    n = len(valid)

    left = start-1

    while left >= 0 and not valid[left]:
        left -= 1

    right = end

    while right < n and not valid[right]:
        right += 1

    left_bridge = start-1-left
    right_bridge = right-end

    if (
        left_bridge > max_bridge
        or right_bridge > max_bridge
    ):
        return None

    if (
        left-anchors+1 < 0
        or right+anchors > n
    ):
        return None

    li = np.arange(
        left-anchors+1, left+1
    )

    ri = np.arange(
        right, right+anchors
    )

    if (
        not valid[li].all()
        or not valid[ri].all()
    ):
        return None

    return li, ri


def remove_ball_outliers_v2(
    df,
    max_burst=8,
    max_bridge=6,
    min_deviation=35.0,
    agreement_px=24.0,
    uncertainty_multiplier=4.0
):
    """Extend conservative burst detection across nearby occlusions."""

    if (
        not isinstance(max_burst, (int, np.integer))
        or not isinstance(max_bridge, (int, np.integer))
        or max_burst < 1
        or max_bridge < 0
        or not np.isfinite([
            min_deviation,
            agreement_px,
            uncertainty_multiplier
        ]).all()
        or min_deviation <= 0
        or agreement_px <= 0
        or uncertainty_multiplier <= 0
    ):
        raise ValueError("Invalid detection parameters")

    # Preserve all first-generation rejection decisions.

    result = remove_ball_outliers_burst(df)

    frames = result["frame"].to_numpy(dtype=float)

    if np.any(np.diff(frames) != 1):
        raise ValueError(
            "Expected consecutive frames"
        )

    xy = result[XY].to_numpy(
        dtype=float, copy=True
    )

    valid = np.isfinite(xy).all(axis=1)

    rejected = result["outlier"].to_numpy(
        dtype=bool, copy=True
    )

    first_pass = rejected.copy()

    added = np.zeros(len(result), dtype=bool)

    confidence_ratio = np.full(
        len(result), np.nan
    )

    candidates = []

    n = len(result)

    for start in range(1, n-1):

        if not valid[start]:
            continue

        for length in range(1, max_burst+1):

            end = start+length

            if end >= n:
                break

            target = np.arange(start, end)

            if not valid[target].all():
                break

            anchors = find_anchors(
                valid,
                start,
                end,
                max_bridge=max_bridge
            )

            if anchors is None:
                continue

            li, ri = anchors

            left, ul, rl = predict_motion(
                xy, li, target
            )

            right, ur, rr = predict_motion(
                xy, ri, target
            )

            # Reject unreliable local motion fits.

            if max(rl, rr) > 8.0:
                continue

            disagreement = np.linalg.norm(
                left-right, axis=1
            )

            if np.any(
                disagreement > agreement_px
            ):
                continue

            dl = np.linalg.norm(
                xy[target]-left, axis=1
            )

            dr = np.linalg.norm(
                xy[target]-right, axis=1
            )

            threshold = np.maximum.reduce([
                np.full(length, min_deviation),
                uncertainty_multiplier*ul,
                uncertainty_multiplier*ur,
                2*disagreement
            ])

            evidence = (
                np.minimum(dl, dr)/threshold
            )

            # Every frame in a burst must be suspicious.

            if np.all(evidence > 1):

                candidates.append((
                    float(evidence.min()),
                    start,
                    end,
                    li,
                    ri
                ))

    # Strongest candidates first.
    # Do not invalidate another accepted candidate's anchors.

    locked_anchors = np.zeros(n, dtype=bool)

    candidates.sort(
        key=lambda c: (c[0], c[2]-c[1]),
        reverse=True
    )

    for evidence, start, end, li, ri in candidates:

        target = np.arange(start, end)

        if (
            rejected[target].any()
            or locked_anchors[target].any()
            or rejected[li].any()
            or rejected[ri].any()
        ):
            continue

        rejected[target] = True
        added[target] = True

        locked_anchors[li] = True
        locked_anchors[ri] = True

        confidence_ratio[target] = evidence

    result["outlier"] = rejected

    result["outlier_first_pass"] = first_pass
    result["outlier_gap_aware"] = added

    result["outlier_evidence_ratio"] = (
        confidence_ratio
    )

    result.loc[rejected, XY] = np.nan

    return result
