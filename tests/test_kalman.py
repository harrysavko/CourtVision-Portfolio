import numpy as np
import pandas as pd
import pytest

from src.kalman import kalman_filter

XY = ["ball_x", "ball_y"]


def trajectory():

    t = np.arange(30)

    return pd.DataFrame({
        "frame": t,
        "ball_x": 10.0 + 4*t,
        "ball_y": 20.0 + 2*t,
        "detected": True
    })


def test_constant_velocity():

    truth = trajectory()
    clean = truth.copy()

    clean.loc[10:19, XY] = np.nan
    clean.loc[10:19, "detected"] = False

    result = kalman_filter(clean)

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

    assert clean.loc[10:19, XY].isna().all().all()


def test_no_future_leakage():

    clean = trajectory()
    clean.loc[10:19, XY] = np.nan

    a = kalman_filter(clean)

    clean.loc[20:, "ball_x"] += 500

    b = kalman_filter(clean)

    pd.testing.assert_frame_equal(
        a.iloc[:20],
        b.iloc[:20]
    )


def test_gap_limit():

    clean = trajectory()
    clean.loc[10:24, XY] = np.nan

    result = kalman_filter(clean, max_gap=10)

    assert result.loc[
        result.interpolated, "frame"
    ].tolist() == list(range(10, 20))

    assert not result.loc[20:24, "usable"].any()


def test_uncertainty_gate():

    clean = trajectory()
    clean.loc[10:19, XY] = np.nan

    result = kalman_filter(
        clean,
        max_position_std=10
    )

    assert 0 < result.interpolated.sum() < 10

    assert (
        result.loc[
            result.interpolated,
            "kalman_position_std_px"
        ] <= 10
    ).all()


def test_leading_and_trailing_gaps():

    clean = trajectory()

    clean.loc[
        [0, 1, 3, 28, 29], XY
    ] = np.nan

    result = kalman_filter(clean)

    assert not result.loc[
        [0, 1, 3], "usable"
    ].any()

    assert result.loc[
        [28, 29], "interpolated"
    ].all()


def test_nonconsecutive_frames():

    with pytest.raises(
        ValueError, match="consecutive"
    ):

        kalman_filter(
            trajectory().drop(index=5)
        )


def test_invalid_parameters():

    with pytest.raises(
        ValueError, match="Invalid"
    ):

        kalman_filter(
            trajectory(),
            measurement_std=0
        )
