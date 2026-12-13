import numpy as np
import pandas as pd
import pytest

from src.kalman_smoother import kalman_smoother

XY = ["ball_x", "ball_y"]


def trajectory():

    t = np.arange(40)

    return pd.DataFrame({
        "frame": t,
        "ball_x": 10.0 + 4*t,
        "ball_y": 20.0 + 2*t,
        "detected": True
    })


def test_constant_velocity_and_preservation():

    truth = trajectory()
    clean = truth.copy()

    clean.loc[10:19, XY] = np.nan
    clean.loc[10:19, "detected"] = False

    original = clean.copy()

    result = kalman_smoother(clean)

    np.testing.assert_allclose(
        result[XY],
        truth[XY],
        atol=0.01
    )

    assert result.interpolated.sum() == 10

    pd.testing.assert_frame_equal(
        result.loc[clean.detected, clean.columns],
        clean.loc[clean.detected]
    )

    pd.testing.assert_frame_equal(clean, original)


def test_uses_future_observations():

    clean = trajectory()

    clean.loc[10:19, XY] = np.nan

    a = kalman_smoother(clean)

    clean.loc[20:, "ball_y"] += 30

    b = kalman_smoother(clean)

    assert not np.allclose(
        a.loc[10:19, XY],
        b.loc[10:19, XY]
    )


def test_rejects_long_and_unbounded_gaps():

    clean = trajectory()

    clean.loc[[0, 1, 38, 39], XY] = np.nan

    clean.loc[10:20, XY] = np.nan

    result = kalman_smoother(clean)

    assert not result.interpolated.any()

    assert result.usable.sum() == 25


def test_uncertainty_gate_rejects_entire_gap():

    clean = trajectory()

    clean.loc[8, XY] = np.nan

    clean.loc[20:29, XY] = np.nan

    result = kalman_smoother(
        clean,
        max_position_std=3
    )

    assert result.loc[8, "interpolated"]

    assert not result.loc[
        20:29, "interpolated"
    ].any()

    assert result.loc[
        20:29, "smoother_position_std_px"
    ].max() > 3


def test_long_gap_breaks_information_flow():

    clean = trajectory()

    clean.loc[4, XY] = np.nan

    clean.loc[10:20, XY] = np.nan

    a = kalman_smoother(clean)

    clean.loc[21:, "ball_y"] += 300

    b = kalman_smoother(clean)

    np.testing.assert_allclose(
        a.loc[4, XY].to_numpy(dtype=float),
        b.loc[4, XY].to_numpy(dtype=float)
    )


def test_all_missing():

    clean = trajectory()

    clean[XY] = np.nan

    assert not kalman_smoother(clean).usable.any()


def test_invalid_input():

    with pytest.raises(
        ValueError, match="consecutive"
    ):

        kalman_smoother(
            trajectory().drop(index=5)
        )

    with pytest.raises(
        ValueError, match="Invalid"
    ):

        kalman_smoother(
            trajectory(),
            measurement_std=0
        )
