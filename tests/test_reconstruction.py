
import numpy as np
import pandas as pd
import pytest

from src.reconstruction import adaptive_linear


def trajectory(n=20):

    frames = np.arange(n)

    return pd.DataFrame({
        "frame": frames,
        "ball_x": 10.0 + 4.0 * frames,
        "ball_y": 20.0 + 2.0 * frames,
    })


def test_recovers_ten_frame_linear_gap():

    truth = trajectory()
    clean = truth.copy()

    clean.loc[4:13, ["ball_x", "ball_y"]] = np.nan

    result = adaptive_linear(clean)

    np.testing.assert_allclose(
        result[["ball_x", "ball_y"]],
        truth[["ball_x", "ball_y"]]
    )

    assert result.loc[
        result["interpolated"], "frame"
    ].tolist() == list(range(4, 14))

    assert result["usable"].all()

    # Verify the original input remains unchanged.

    assert clean.loc[4:13, "ball_x"].isna().all()


def test_rejects_curved_motion():

    clean = trajectory()

    clean["ball_y"] = clean["frame"].astype(float)**2

    clean.loc[4:13, ["ball_x", "ball_y"]] = np.nan

    result = adaptive_linear(clean)

    assert not result["interpolated"].any()
    assert not result.loc[4:13, "usable"].any()


def test_respects_maximum_gap():

    clean = trajectory()

    clean.loc[4:14, ["ball_x", "ball_y"]] = np.nan

    result = adaptive_linear(clean)

    assert not result["interpolated"].any()


def test_no_extrapolation():

    clean = trajectory()

    clean.loc[
        [0, 1, 18, 19], ["ball_x", "ball_y"]
    ] = np.nan

    result = adaptive_linear(clean)

    assert not result["interpolated"].any()


def test_requires_observed_velocity_support():

    clean = trajectory()

    clean.loc[[3, 5], ["ball_x", "ball_y"]] = np.nan

    result = adaptive_linear(clean)

    assert not result["interpolated"].any()


def test_preserves_observations_and_metadata():

    clean = trajectory()

    clean["detected"] = True

    clean.loc[6, ["ball_x", "ball_y"]] = np.nan
    clean.loc[6, "detected"] = False

    result = adaptive_linear(clean)

    pd.testing.assert_series_equal(
        result["detected"],
        clean["detected"]
    )

    pd.testing.assert_frame_equal(
        result.loc[clean["detected"], clean.columns],
        clean.loc[clean["detected"]]
    )

    assert result.loc[6, "interpolated"]


def test_rejects_nonconsecutive_frames():

    with pytest.raises(ValueError, match="consecutive"):

        adaptive_linear(
            trajectory().drop(index=5)
        )
