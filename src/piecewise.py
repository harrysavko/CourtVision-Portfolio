"""Conservative reconstruction of hidden velocity-change events."""

import numpy as np


def design(t, event=None, quadratic=False):

    columns = [
        np.ones(len(t)),
        t
    ]

    if quadratic:
        columns.append(t**2)

    if event is not None:
        columns.append(
            np.maximum(t-event, 0)
        )

    return np.column_stack(columns)


def fit_model(t, xy, target, event=None, quadratic=False):

    matrix = design(t, event, quadratic)

    beta, _, rank, _ = np.linalg.lstsq(
        matrix, xy, rcond=None
    )

    if rank < matrix.shape[1]:
        return None

    residual = xy - matrix @ beta

    prediction = (
        design(target, event, quadratic) @ beta
    )

    return {
        "prediction": prediction,
        "sse": float(np.sum(residual**2)),
        "jump": (
            float(np.linalg.norm(beta[-1]))
            if event is not None else 0.0
        ),
        "event": event
    }


def fit_event_model(
    xy,
    start,
    end,
    noise,
    anchors=10,
    min_anchors=6,
    max_gap=10,
    max_disagreement=2.5,
    max_uncertainty=2.5
):
    """Estimate a hidden event using observed anchors only."""

    xy = np.asarray(xy, dtype=float)

    if (
        xy.ndim != 2
        or xy.shape[1] != 2
        or not 0 < start < end < len(xy)
        or end-start > max_gap
        or not np.isfinite(noise)
        or noise < 0
        or noise >= 1.75
    ):
        return None

    # Use only contiguous observed anchors.

    left = []

    for i in range(start-1, max(-1, start-anchors-1), -1):

        if not np.isfinite(xy[i]).all():
            break

        left.append(i)

    left.reverse()

    right = []

    for i in range(end, min(len(xy), end+anchors)):

        if not np.isfinite(xy[i]).all():
            break

        right.append(i)

    if (
        len(left) < min_anchors
        or len(right) < min_anchors
    ):
        return None

    # Never use positions inside the reconstruction gap.

    if np.isfinite(xy[start:end]).any():
        return None

    indices = np.array(left + right)

    center = (start + end - 1) / 2

    t = indices.astype(float) - center

    target = (
        np.arange(start, end, dtype=float)
        - center
    )

    observations = xy[indices]

    sigma = max(float(noise), 0.25)

    events = (
        np.arange(start-1, end+0.125, 0.25)
        - center
    )

    best_models = []

    for quadratic in (False, True):

        smooth = fit_model(
            t,
            observations,
            target,
            quadratic=quadratic
        )

        if smooth is None:
            return None

        fits = []

        for event in events:

            fit = fit_model(
                t,
                observations,
                target,
                event=event,
                quadratic=quadratic
            )

            if fit is not None:
                fits.append(fit)

        if not fits:
            return None

        best = min(
            fits,
            key=lambda f: f["sse"]
        )

        # Require convincing evidence of abrupt motion.

        if best["jump"] < 8.0:
            return None

        improvement = (
            smooth["sse"] - best["sse"]
        )

        if improvement < 16*sigma**2:
            return None

        # Reject poor fits to observed anchors.

        residual_rmse = np.sqrt(
            best["sse"] / len(indices)
        )

        if residual_rmse > max(1.0, 2.5*sigma):
            return None

        # Examine event times with nearly equivalent fits.
        # This is a heuristic sensitivity check, not a
        # calibrated statistical confidence interval.

        plausible = [
            f for f in fits
            if f["sse"] <= (
                best["sse"] + 3.84*sigma**2
            )
        ]

        plausible_times = [
            f["event"] for f in plausible
        ]

        if (
            min(plausible_times) <= events[0]
            or max(plausible_times) >= events[-1]
        ):
            return None

        uncertainty = max(
            np.linalg.norm(
                f["prediction"] - best["prediction"],
                axis=1
            ).max()

            for f in plausible
        )

        if uncertainty > max_uncertainty:
            return None

        best["uncertainty"] = float(uncertainty)

        best_models.append(best)

    linear, quadratic = best_models

    disagreement = float(
        np.linalg.norm(
            linear["prediction"]
            - quadratic["prediction"],
            axis=1
        ).max()
    )

    if disagreement > max_disagreement:
        return None

    if abs(
        linear["event"] - quadratic["event"]
    ) > 1.5:
        return None

    prediction = (
        linear["prediction"]
        + quadratic["prediction"]
    ) / 2

    if not np.isfinite(prediction).all():
        return None

    return {
        "prediction": prediction,

        "event_frame": float(
            center + (
                linear["event"]
                + quadratic["event"]
            ) / 2
        ),

        "velocity_change": float(
            (
                linear["jump"]
                + quadratic["jump"]
            ) / 2
        ),

        "disagreement": disagreement,

        "uncertainty": max(
            linear["uncertainty"],
            quadratic["uncertainty"]
        )
    }
