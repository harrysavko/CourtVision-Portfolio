import numpy as np
import pandas as pd
import pytest

from src.outliers import remove_ball_outliers_burst


def track():

    t = np.arange(30)

    return pd.DataFrame({
        "frame": t,
        "ball_x": 100.0 + 8*t,
        "ball_y": 200.0 + 2*t,
        "detected": True
    })


@pytest.mark.parametrize("length", [1, 2, 3, 5])
def test_false_burst(length):

    df = track()

    df.loc[
        10:9+length,
        ["ball_x", "ball_y"]
    ] += [160, -100]

    before = df.copy()

    result = remove_ball_outliers_burst(df)

    assert result.index[
        result.outlier
    ].tolist() == list(range(10, 10+length))

    assert result.loc[
        result.outlier,
        ["ball_x", "ball_y"]
    ].isna().all().all()

    pd.testing.assert_frame_equal(df, before)

    pd.testing.assert_frame_equal(
        result.loc[~result.outlier, df.columns],
        df.loc[~result.outlier]
    )


@pytest.mark.parametrize(
    "kind",
    ["smooth", "bounce", "contact", "noise"]
)
def test_preserves_valid_motion(kind):

    df = track()
    t = df.frame.to_numpy()

    if kind == "smooth":

        df["ball_y"] = 200 + 0.4*(t-15)**2

    elif kind == "bounce":

        df["ball_y"] = 200 + 15*np.abs(t-15)

    elif kind == "contact":

        df["ball_x"] = (
            100 + 8*t
            - 40*np.maximum(t-15, 0)
        )

    else:

        rng = np.random.default_rng(7)

        df[["ball_x", "ball_y"]] += rng.normal(
            0, 3, (30, 2)
        )

    result = remove_ball_outliers_burst(df)

    assert not result.outlier.any()


def test_missing_and_boundary_are_not_reconstructed():

    df = track()

    df.loc[0:1, "ball_x"] += 200

    df.loc[
        12,
        ["ball_x", "ball_y"]
    ] = np.nan

    result = remove_ball_outliers_burst(df)

    assert not result.outlier.any()

    assert pd.isna(result.loc[12, "ball_x"])


def test_nonconsecutive_frames_are_not_used_as_anchors():

    df = track().drop(index=9)

    df.loc[10, "ball_x"] += 200

    result = remove_ball_outliers_burst(df)

    assert not result.outlier.any()
