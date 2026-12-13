import numpy as np
import pandas as pd
import pytest

import src.hybrid as hybrid

XY = ["ball_x", "ball_y"]


def track():

    t = np.arange(30)

    return pd.DataFrame({
        "frame": t,
        "ball_x": 10.0 + 4*t,
        "ball_y": 20.0 + 2*t,
        "detected": True
    })


def mock_models(
    monkeypatch,
    spline,
    smoother,
    physics,
    std=1.0
):

    def model(offset):

        def predict(df, **kwargs):

            result = df.copy()

            missing = result[XY].isna().any(axis=1)

            if offset is not None:

                result.loc[missing, XY] = (
                    track().loc[missing, XY] + offset
                )

            result["smoother_position_std_px"] = std

            return result

        return predict

    monkeypatch.setattr(
        hybrid, "cubic_spline", model(spline)
    )

    monkeypatch.setattr(
        hybrid, "kalman_smoother", model(smoother)
    )

    monkeypatch.setattr(
        hybrid, "physics_reconstruction", model(physics)
    )


def test_prefers_spline_and_preserves_data(monkeypatch):

    mock_models(monkeypatch, 0, 0.5, 1.0)

    clean = track()

    clean.loc[10:19, XY] = np.nan
    clean.loc[10:19, "detected"] = False

    original = clean.copy()

    result = hybrid.hybrid_reconstruction(clean)

    assert result.interpolated.sum() == 10

    assert (
        result.loc[10:19, "reconstruction_method"]
        == "cubic_spline"
    ).all()

    np.testing.assert_allclose(
        result[XY], track()[XY]
    )

    pd.testing.assert_frame_equal(clean, original)

    pd.testing.assert_frame_equal(
        result[clean.columns].loc[clean.detected],
        clean.loc[clean.detected]
    )


@pytest.mark.parametrize(
    "models", [
        (0, None, None),
        (0, 20, -20)
    ]
)
def test_rejects_uncorroborated_gap(monkeypatch, models):

    mock_models(monkeypatch, *models)

    clean = track()
    clean.loc[10:19, XY] = np.nan

    result = hybrid.hybrid_reconstruction(clean)

    assert not result.interpolated.any()

    assert not result.loc[10:19, "usable"].any()


def test_fallback_to_smoother(monkeypatch):

    mock_models(monkeypatch, None, 0, 0.5)

    clean = track()
    clean.loc[10:19, XY] = np.nan

    result = hybrid.hybrid_reconstruction(clean)

    assert (
        result.loc[10:19, "reconstruction_method"]
        == "kalman_smoother"
    ).all()


def test_uncertain_smoother_only_corroborates(monkeypatch):

    mock_models(
        monkeypatch, None, 0, 0.5, std=5.0
    )

    clean = track()
    clean.loc[10:19, XY] = np.nan

    result = hybrid.hybrid_reconstruction(clean)

    assert (
        result.loc[10:19, "reconstruction_method"]
        == "physics"
    ).all()


def test_rejects_long_and_boundary_gaps(monkeypatch):

    mock_models(monkeypatch, 0, 0, 0)

    clean = track()

    clean.loc[[0, 1, 28, 29], XY] = np.nan
    clean.loc[10:20, XY] = np.nan

    result = hybrid.hybrid_reconstruction(clean)

    assert not result.interpolated.any()


def test_real_models_on_linear_trajectory():

    truth = track()
    clean = truth.copy()

    clean.loc[10:19, XY] = np.nan

    result = hybrid.hybrid_reconstruction(clean)

    assert result.interpolated.sum() == 10

    np.testing.assert_allclose(
        result[XY],
        truth[XY],
        atol=1e-8
    )
