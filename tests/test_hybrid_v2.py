import numpy as np
import pandas as pd
import pytest

from src.hybrid_v2 import (
    estimate_noise,
    noise_group,
    motion_change,
    choose_candidate,
    hybrid_reconstruction_v2
)


XY = ["ball_x", "ball_y"]


def track():

    t = np.arange(60)

    return pd.DataFrame({
        "frame": t,
        "ball_x": 100.0 + 5*t,
        "ball_y": 200.0 + 2*t + 0.02*t**2,
        "detected": True
    })


def test_low_noise_estimation():

    df = track()

    df.loc[25:27, XY] = np.nan

    noise = estimate_noise(df, 25, 28)

    assert noise < 0.01
    assert noise_group(noise) == "low"


def test_unknown_noise():

    df = track()

    df.loc[2:57, XY] = np.nan

    assert np.isnan(
        estimate_noise(df, 2, 58)
    )

    assert noise_group(np.nan) == "unknown"


def candidates():

    base = np.array([
        [10., 20.],
        [11., 21.]
    ])

    return {
        "cubic_spline": base + 0.1,
        "kalman_smoother": base + 0.2,
        "physics": base + 0.3,
        "guarded_physics": base + 0.3,
        "adaptive_linear": base + 0.4
    }


@pytest.mark.parametrize(
    "group, expected",
    [
        ("low", "cubic_spline"),
        ("moderate", "guarded_physics"),
        ("high", "physics")
    ]
)
def test_noise_aware_selection(group, expected):

    selected, disagreement = choose_candidate(
        candidates(),
        group,
        np.array([1., 1.]),
        2
    )

    assert selected == expected
    assert np.isfinite(disagreement)


def test_high_noise_requires_corroboration():

    available = candidates()

    available["adaptive_linear"] += 20

    selected, _ = choose_candidate(
        available,
        "high",
        np.array([1., 1.]),
        2
    )

    assert selected is None


def test_high_noise_long_gap_abstains():

    selected, _ = choose_candidate(
        candidates(),
        "high",
        np.array([1., 1.]),
        6
    )

    assert selected is None


def test_motion_change_detection():

    df = track()

    t = df.frame.to_numpy()

    df["ball_x"] -= 30*np.maximum(t-30, 0)

    df.loc[28:32, XY] = np.nan

    change = motion_change(
        df[XY].to_numpy(), 28, 33
    )

    assert change > 25


def test_smooth_gap_and_observation_preservation():

    df = track()
    truth = df[XY].copy()

    df.loc[25:27, XY] = np.nan

    before = df.copy(deep=True)

    result = hybrid_reconstruction_v2(df)

    observed = df[XY].notna().all(axis=1)

    pd.testing.assert_frame_equal(df, before)

    np.testing.assert_array_equal(
        result.loc[observed, XY].to_numpy(),
        df.loc[observed, XY].to_numpy()
    )

    assert result.loc[
        25:27, "interpolated"
    ].all()

    error = np.linalg.norm(
        result.loc[25:27, XY].to_numpy()
        - truth.loc[25:27, XY].to_numpy(),
        axis=1
    )

    assert error.max() < 1.0


def test_boundary_and_long_gap_abstention():

    df = track()

    df.loc[:2, XY] = np.nan
    df.loc[20:35, XY] = np.nan

    result = hybrid_reconstruction_v2(df)

    assert not result.loc[:2, "usable"].any()

    assert not result.loc[
        20:35, "usable"
    ].any()

    assert (
        result.loc[:2, "reconstruction_reason"]
        == "boundary_gap"
    ).all()

    assert (
        result.loc[20:35, "reconstruction_reason"]
        == "gap_too_long"
    ).all()
