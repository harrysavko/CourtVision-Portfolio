import numpy as np
import pandas as pd
import pytest

from scripts.benchmark_stress import (
    SCENARIOS,
    make_case,
    score,
    merge,
    empty
)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_repeatable_case(scenario):

    truth, raw, missing, outlier = make_case(
        scenario, 42
    )

    truth2, raw2, missing2, outlier2 = make_case(
        scenario, 42
    )

    pd.testing.assert_frame_equal(truth, truth2)
    pd.testing.assert_frame_equal(raw, raw2)

    np.testing.assert_array_equal(
        missing, missing2
    )

    np.testing.assert_array_equal(
        outlier, outlier2
    )

    assert len(truth) == 100

    assert np.isfinite(
        truth[["ball_x", "ball_y"]]
    ).all().all()

    assert np.array_equal(
        raw["ball_x"].isna(), missing
    )

    assert not (missing & outlier).any()


def test_missing_and_bad_predictions():

    truth = pd.DataFrame({
        "frame": [0, 1, 2],
        "ball_x": [0., 0., 0.],
        "ball_y": [0., 0., 0.]
    })

    pred = pd.DataFrame({
        "frame": [2, 0],
        "ball_x": [4., 0.],
        "ball_y": [0., 0.]
    })

    stats = score(
        truth,
        pred,
        np.ones(3, dtype=bool)
    )

    assert stats == dict(
        targets=3,
        accepted=2,
        safe=1,
        sse=16.,
        max=4.
    )

    total = empty()

    merge(total, stats)
    merge(total, stats)

    assert total == dict(
        targets=6,
        accepted=4,
        safe=2,
        sse=32.,
        max=4.
    )
