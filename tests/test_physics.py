import numpy as np
import pandas as pd
import pytest

from src.physics import physics_reconstruction

XY = ["ball_x", "ball_y"]


def trajectory(acceleration=0.8):

    t = np.arange(40, dtype=float)

    return pd.DataFrame({
        "frame": t.astype(int),
        "ball_x": 50 + 4*t + 0.1*acceleration*t**2,
        "ball_y": 100 + 2*t + 0.5*acceleration*t**2,
        "detected": True,
    })


@pytest.mark.parametrize(
    "acceleration", [0.0, 0.8]
)
def test_exact_motion_and_preservation(acceleration):

    truth = trajectory(acceleration)

    clean = truth.copy()

    clean.loc[10:19, XY] = np.nan
    clean.loc[10:19, "detected"] = False

    original = clean.copy()

    result = physics_reconstruction(clean)

    np.testing.assert_allclose(
        result[XY],
        truth[XY],
        atol=1e-9
    )

    assert result.interpolated.sum() == 10

    pd.testing.assert_frame_equal(
        result.loc[clean.detected, clean.columns],
        clean.loc[clean.detected]
    )

    pd.testing.assert_frame_equal(clean, original)


def test_rejects_abrupt_direction_change():

    clean = trajectory(0)

    t = clean["frame"].to_numpy()

    clean["ball_y"] = (
        100.0 + 20 * np.abs(t - 15)
    )

    clean.loc[10:19, XY] = np.nan

    assert not physics_reconstruction(
        clean
    ).interpolated.any()

    assert physics_reconstruction(
        clean,
        max_disagreement_px=None
    ).interpolated.sum() == 10


def test_rejects_inconsistent_support():

    clean = trajectory()

    clean.loc[10:19, XY] = np.nan

    clean.loc[6, "ball_y"] += 100

    assert not physics_reconstruction(
        clean
    ).interpolated.any()


def test_long_and_boundary_gaps():

    clean = trajectory()

    clean.loc[
        [0, 1, 38, 39], XY
    ] = np.nan

    clean.loc[10:20, XY] = np.nan

    assert not physics_reconstruction(
        clean
    ).interpolated.any()


def test_requires_original_support():

    clean = trajectory()

    clean.loc[[9, 11], XY] = np.nan

    assert not physics_reconstruction(
        clean
    ).interpolated.any()


def test_invalid_input():

    with pytest.raises(
        ValueError, match="consecutive"
    ):

        physics_reconstruction(
            trajectory().drop(index=5)
        )

    with pytest.raises(
        ValueError, match="Invalid"
    ):

        physics_reconstruction(
            trajectory(),
            max_gap=0
        )
