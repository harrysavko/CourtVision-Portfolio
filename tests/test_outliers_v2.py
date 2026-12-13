import numpy as np
import pandas as pd
import pytest

from src.outliers_v2 import (
    remove_ball_outliers_v2
)


XY = ["ball_x", "ball_y"]


def track():

    t = np.arange(60, dtype=float)

    return pd.DataFrame({
        "frame": t.astype(int),
        "ball_x": 100+6*t,
        "ball_y": 200+2*t,
        "detected": True
    })


@pytest.mark.parametrize(
    "length, missing_side",
    [
        (2, "right"),
        (4, "left"),
        (6, None),
        (7, "right")
    ]
)
def test_difficult_false_bursts(
    length, missing_side
):

    df = track()

    start = 25
    end = start+length

    df.loc[start:end-1, XY] += [
        140, -100
    ]

    if missing_side == "right":

        df.loc[end:end+3, XY] = np.nan

    elif missing_side == "left":

        df.loc[start-4:start-1, XY] = np.nan

    before = df.copy(deep=True)

    result = remove_ball_outliers_v2(df)

    assert result.index[
        result.outlier
    ].tolist() == list(range(start, end))

    pd.testing.assert_frame_equal(
        df, before
    )

    retained = ~result.outlier

    pd.testing.assert_frame_equal(
        result.loc[retained, df.columns],
        df.loc[retained]
    )


@pytest.mark.parametrize(
    "kind", ["bounce", "contact", "noise"]
)
def test_preserves_valid_observations(kind):

    df = track()
    t = df.frame.to_numpy()

    if kind == "bounce":

        df["ball_y"] = (
            600-12*np.abs(t-30)
        )

    elif kind == "contact":

        df["ball_x"] -= (
            25*np.maximum(t-30, 0)
        )

    else:

        rng = np.random.default_rng(15)

        df[XY] += rng.normal(
            0, 2, (len(df), 2)
        )

    result = remove_ball_outliers_v2(df)

    assert not result.outlier.any()

    np.testing.assert_array_equal(
        result[XY].to_numpy(),
        df[XY].to_numpy()
    )


def test_preserves_existing_rejections():

    df = track()

    df.loc[12, "ball_x"] += 200

    df.loc[30:31, XY] += [
        140, -100
    ]

    df.loc[32:35, XY] = np.nan

    result = remove_ball_outliers_v2(df)

    assert result.loc[
        12, "outlier_first_pass"
    ]

    assert result.loc[
        30:31, "outlier_gap_aware"
    ].all()

    assert result.loc[
        32:35, XY
    ].isna().all().all()


def test_boundary_abstention():

    df = track()

    df.loc[:2, XY] += 200

    result = remove_ball_outliers_v2(df)

    assert not result.outlier.any()
