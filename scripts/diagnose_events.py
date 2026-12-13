"""Diagnose event reconstruction failures and compare model families."""

from collections import Counter
from itertools import product

import numpy as np

from scripts.benchmark_stress import (
    SCENARIOS, XY, make_case, score, merge, empty
)

from scripts.benchmark_noise import print_results

from src.outliers import remove_ball_outliers_burst
from src.hybrid_v2 import hybrid_reconstruction_v2
from src.piecewise import fit_model


def get_anchors(xy, start, end, limit=10):

    left = []
    right = []

    for i in range(
        start-1, max(-1, start-limit-1), -1
    ):

        if not np.isfinite(xy[i]).all():
            break

        left.append(i)

    for i in range(
        end, min(len(xy), end+limit)
    ):

        if not np.isfinite(xy[i]).all():
            break

        right.append(i)

    if len(left) < 6 or len(right) < 6:
        return None

    return np.array(left[::-1] + right)


def diagnose_original(xy, start, end, noise):

    failures = []

    if not np.isfinite(noise) or noise >= 1.75:
        failures.append("high_or_unknown_noise")

    indices = get_anchors(xy, start, end)

    if indices is None:
        return ["insufficient_anchors"]

    center = (start+end-1)/2

    t = indices-center
    target = np.arange(start, end)-center
    observations = xy[indices]

    sigma = max(float(noise), 0.25)

    events = (
        np.arange(start-1, end+0.125, 0.25)
        - center
    )

    best_models = []

    for quadratic in (False, True):

        label = "quadratic" if quadratic else "linear"

        smooth = fit_model(
            t, observations, target,
            quadratic=quadratic
        )

        fits = [
            fit_model(
                t, observations, target,
                event=e,
                quadratic=quadratic
            )
            for e in events
        ]

        fits = [f for f in fits if f is not None]

        best = min(
            fits, key=lambda f: f["sse"]
        )

        if best["jump"] < 8:
            failures.append(label+"_small_jump")

        improvement = smooth["sse"]-best["sse"]

        if improvement < 16*sigma**2:
            failures.append(label+"_weak_evidence")

        residual = np.sqrt(
            best["sse"]/len(indices)
        )

        if residual > max(1, 2.5*sigma):
            failures.append(label+"_poor_fit")

        plausible = [
            f for f in fits
            if f["sse"] <= (
                best["sse"]+3.84*sigma**2
            )
        ]

        times = [
            f["event"] for f in plausible
        ]

        if (
            min(times) <= events[0]
            or max(times) >= events[-1]
        ):
            failures.append(label+"_boundary")

        uncertainty = max(
            np.linalg.norm(
                f["prediction"]-best["prediction"],
                axis=1
            ).max()
            for f in plausible
        )

        if uncertainty > 2.5:
            failures.append(label+"_uncertainty")

        best_models.append(best)

    linear, quadratic = best_models

    disagreement = np.linalg.norm(
        linear["prediction"]
        - quadratic["prediction"],
        axis=1
    ).max()

    if disagreement > 2.5:
        failures.append("model_disagreement")

    if abs(
        linear["event"]-quadratic["event"]
    ) > 1.5:
        failures.append("event_time_disagreement")

    return failures or ["accepted"]


def coordinate_model(
    xy, start, end, noise, max_degree=2
):

    if (
        not np.isfinite(noise)
        or noise >= 1.75
    ):
        return None

    indices = get_anchors(xy, start, end)

    if indices is None:
        return None

    center = (start+end-1)/2

    t = indices-center
    target = np.arange(start, end)-center

    observations = xy[indices]

    sigma = max(float(noise), 0.25)
    n = len(indices)

    degrees = range(1, max_degree+1)

    events = (
        np.arange(start-1, end+0.125, 0.25)
        - center
    )

    def fit(axis, degree, hinge, event):

        a = [t**k for k in range(degree+1)]

        b = [
            target**k
            for k in range(degree+1)
        ]

        if hinge:

            a.append(np.maximum(t-event, 0))
            b.append(np.maximum(target-event, 0))

        a = np.column_stack(a)
        b = np.column_stack(b)

        if np.linalg.matrix_rank(a) < a.shape[1]:
            return None

        inverse = np.linalg.pinv(a)

        beta = inverse @ observations[:, axis]

        prediction = b @ beta

        residual = observations[:, axis]-a @ beta

        sse = np.sum(residual**2)

        cost = (
            sse/sigma**2
            + a.shape[1]*np.log(n)
        )

        variance = sigma**2*np.sum(
            (b @ inverse)**2,
            axis=1
        )

        return {
            "cost": float(cost),
            "prediction": prediction,
            "variance": variance,
            "jump": beta[-1] if hinge else 0
        }

    smooth_cost = sum(

        min(
            fit(axis, degree, False, None)["cost"]
            for degree in degrees
        )

        for axis in (0, 1)
    )

    candidates = []

    for event in events:

        axes = []

        for axis in (0, 1):

            fits = [
                fit(axis, degree, hinge, event)

                for degree, hinge in product(
                    degrees, (False, True)
                )
            ]

            axes.append([
                f for f in fits
                if f is not None
            ])

        for x, y in product(*axes):

            jump = np.hypot(
                x["jump"], y["jump"]
            )

            if jump < 8:
                continue

            cost = (
                x["cost"]+y["cost"]+np.log(n)
            )

            prediction = np.column_stack([
                x["prediction"],
                y["prediction"]
            ])

            variance = np.column_stack([
                x["variance"],
                y["variance"]
            ])

            candidates.append(
                (cost, prediction, variance)
            )

    if not candidates:
        return None

    costs = np.array([
        c[0] for c in candidates
    ])

    best = costs.min()

    if smooth_cost-best < 12:
        return None

    # Average plausible models, penalizing complexity.

    weights = np.exp(
        -0.5*(costs-best)
    )

    weights /= weights.sum()

    predictions = np.array([
        c[1] for c in candidates
    ])

    variances = np.array([
        c[2] for c in candidates
    ])

    average = np.einsum(
        "i,ijk->jk", weights, predictions
    )

    uncertainty = np.einsum(
        "i,ijk->jk",
        weights,
        variances+(predictions-average)**2
    )

    uncertainty = float(
        np.sqrt(
            uncertainty.sum(axis=1)
        ).max()
    )

    return {
        "prediction": average,
        "uncertainty": uncertainty
    }


def run(trials=30, seed=20261203):

    seeds = np.random.SeedSequence(seed).spawn(
        len(SCENARIOS)*trials
    )

    names = (
        "axis_quadratic",
        "axis_quadratic_guarded",
        "axis_cubic",
        "axis_cubic_guarded"
    )

    overall = {
        name: empty() for name in names
    }

    scenarios = {}

    for i, scenario in enumerate(SCENARIOS):

        failures = Counter()

        totals = {
            name: empty() for name in names
        }

        uncertainties = {
            2: [],
            3: []
        }

        eligible_gaps = 0

        for j in range(trials):

            truth, raw, _, _ = make_case(
                scenario, seeds[i*trials+j]
            )

            clean = remove_ball_outliers_burst(raw)

            v2 = hybrid_reconstruction_v2(clean)

            xy = clean[XY].to_numpy(dtype=float)

            eligible = np.flatnonzero(
                v2["reconstruction_reason"]
                .eq("possible_abrupt_motion")
                .to_numpy()
            )

            if not len(eligible):
                continue

            gaps = np.split(
                eligible,
                np.flatnonzero(
                    np.diff(eligible) != 1
                )+1
            )

            for gap in gaps:

                eligible_gaps += 1

                start = int(gap[0])
                end = int(gap[-1])+1

                noise = float(
                    v2.loc[start, "estimated_noise_px"]
                )

                failures.update(
                    diagnose_original(
                        xy, start, end, noise
                    )
                )

                target = np.zeros(
                    len(clean), dtype=bool
                )

                target[gap] = True

                for degree, name in (
                    (2, "axis_quadratic"),
                    (3, "axis_cubic")
                ):

                    candidate = coordinate_model(
                        xy, start, end, noise,
                        max_degree=degree
                    )

                    if candidate is not None:

                        uncertainties[degree].append(
                            candidate["uncertainty"]
                        )

                    for guarded in (False, True):

                        label = (
                            name+"_guarded"
                            if guarded else name
                        )

                        prediction = clean.copy()

                        if candidate is not None:

                            if (
                                not guarded
                                or candidate["uncertainty"] <= 2.5
                            ):

                                prediction.loc[
                                    gap, XY
                                ] = candidate["prediction"]

                        stats = score(
                            truth,
                            prediction,
                            target,
                            tolerance=3
                        )

                        merge(totals[label], stats)
                        merge(overall[label], stats)

        print(
            f"Completed {scenario}: "
            f"{eligible_gaps} eligible gaps",
            flush=True
        )

        if eligible_gaps == 0:
            continue

        print("\nORIGINAL REJECTION CRITERIA")

        for reason, count in failures.most_common():

            print(
                f"{reason:32} "
                f"{count}/{eligible_gaps}"
            )

        print("\nESTIMATED MODEL UNCERTAINTY")

        for degree, values in uncertainties.items():

            if values:

                print(
                    f"Maximum degree {degree}: "
                    f"median={np.median(values):.3f} px"
                )

        scenarios[scenario] = totals

    print_results(
        "EVENT MODEL COMPARISON",
        scenarios
    )

    if any(
        r["targets"] for r in overall.values()
    ):

        print_results(
            "OVERALL EVENT TARGETS",
            {"all events": overall}
        )


if __name__ == "__main__":
    run()
