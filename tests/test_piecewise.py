import numpy as np
import pandas as pd

from src.piecewise import fit_event_model

from src.hybrid_v2 import hybrid_reconstruction_v2
from src.hybrid_v3 import hybrid_reconstruction_v3


XY = ["ball_x", "ball_y"]


def trajectory():

    t = np.arange(80, dtype=float)

    x = (
        100 + 8*t
        - 20*np.maximum(t-40, 0)
    )

    y = (
        200 + 4*t
        - 12*np.maximum(t-40, 0)
    )

    return np.column_stack([x, y])


def missing_event():

    truth = trajectory()

    observed = truth.copy()

    observed[35:45] = np.nan

    return truth, observed


def test_hidden_event_time():

    truth, observed = missing_event()

    event = fit_event_model(
        observed, 35, 45, noise=0
    )

    assert event is not None

    assert abs(
        event["event_frame"]-40
    ) < 0.5


def test_hidden_event_accuracy():

    truth, observed = missing_event()

    event = fit_event_model(
        observed, 35, 45, noise=0
    )

    assert event is not None

    error = np.linalg.norm(
        event["prediction"]-truth[35:45],
        axis=1
    )

    assert error.max() < 0.5


def test_smooth_motion_rejected_as_event():

    t = np.arange(80, dtype=float)

    xy = np.column_stack([
        100 + 8*t,
        200 + 2*t + 0.01*t**2
    ])

    xy[35:45] = np.nan

    assert fit_event_model(
        xy, 35, 45, noise=0
    ) is None


def test_insufficient_anchors():

    _, observed = missing_event()

    observed[30:35] = np.nan

    assert fit_event_model(
        observed, 35, 45, noise=0
    ) is None


def test_high_noise_abstention():

    _, observed = missing_event()

    assert fit_event_model(
        observed, 35, 45, noise=3
    ) is None


def test_no_input_mutation():

    _, observed = missing_event()

    before = observed.copy()

    fit_event_model(
        observed, 35, 45, noise=0
    )

    np.testing.assert_array_equal(
        observed, before
    )


def test_hybrid_v3_preserves_v2():

    truth, observed = missing_event()

    df = pd.DataFrame({
        "frame": np.arange(len(observed)),
        "ball_x": observed[:, 0],
        "ball_y": observed[:, 1],
        "detected": np.isfinite(
            observed
        ).all(axis=1)
    })

    before = df.copy(deep=True)

    v2 = hybrid_reconstruction_v2(df)
    v3 = hybrid_reconstruction_v3(df)

    pd.testing.assert_frame_equal(df, before)

    preserved = v2["usable"].to_numpy()

    np.testing.assert_array_equal(
        v3.loc[preserved, XY].to_numpy(),
        v2.loc[preserved, XY].to_numpy()
    )

    assert v3.loc[
        35:44, "usable"
    ].all()

    assert v3.loc[
        35:44, "reconstruction_method"
    ].eq("piecewise_event").all()

    error = np.linalg.norm(
        v3.loc[35:44, XY].to_numpy()
        - truth[35:45],
        axis=1
    )

    assert error.max() < 0.5
