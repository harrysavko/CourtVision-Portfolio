import numpy as np
import pandas as pd
import pytest

from src.spline import cubic_spline

XY = ["ball_x", "ball_y"]


def trajectory(degree=2):

    t = np.arange(24, dtype=float)

    return pd.DataFrame({
        "frame": t.astype(int),
        "ball_x": 10 + 4*t,
        "ball_y": 20 + 0.1*t**degree,
        "detected": True
    })


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_recovers_polynomial(degree):

    truth = trajectory(degree)
    clean = truth.copy()

    clean.loc[6:15, XY] = np.nan
    clean.loc[6:15, "detected"] = False

    result = cubic_spline(clean)

    np.testing.assert_allclose(
        result[XY],
        truth[XY],
        atol=1e-9
    )

    assert result.loc[
        result.interpolated, "frame"
    ].tolist() == list(range(6, 16))

    pd.testing.assert_frame_equal(
        result.loc[clean.detected, clean.columns],
        clean.loc[clean.detected]
    )

    assert clean.loc[6:15, XY].isna().all().all()


def test_rejects_unstable_fit():

    clean = trajectory()

    clean.loc[6:15, XY] = np.nan
    clean.loc[3, "ball_y"] += 100

    assert not cubic_spline(clean).interpolated.any()

    assert cubic_spline(
        clean,
        max_disagreement_px=None
    ).interpolated.sum() == 10


def test_no_extrapolation_or_long_gap():

    clean = trajectory()

    clean.loc[[0, 1, 23], XY] = np.nan
    clean.loc[6:16, XY] = np.nan

    assert not cubic_spline(clean).interpolated.any()


def test_requires_support():

    clean = trajectory()

    clean.loc[[4, 6], XY] = np.nan

    assert not cubic_spline(clean).interpolated.any()


def test_rejects_nonconsecutive_frames():

    with pytest.raises(ValueError, match="consecutive"):

        cubic_spline(
            trajectory().drop(index=5)
        )
