
import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    evaluate_tracking,
    load_ground_truth
)


def track(rows):
    return pd.DataFrame(
        rows,
        columns=["frame", "ball_x", "ball_y"]
    )


def test_perfect_tracking():

    truth = track([
        (0, 1, 2),
        (1, 3, 4)
    ])

    result = evaluate_tracking(truth, truth)

    assert result["rmse_px"] == 0
    assert result["coverage_pct"] == 100


def test_euclidean_error_and_frame_alignment():

    truth = track([
        (0, 0, 0),
        (1, 0, 0)
    ])

    pred = track([
        (1, 3, 4),
        (0, 0, 0)
    ])

    result = evaluate_tracking(truth, pred)

    assert result["rmse_px"] == pytest.approx(
        np.sqrt(25 / 2)
    )

    assert result["mae_px"] == 2.5
    assert result["max_error_px"] == 5


def test_missing_and_nonfinite_coordinates():

    truth = track([
        (0, 0, 0),
        (1, 1, 1),
        (2, 2, 2),
        (3, 3, 3)
    ])

    pred = track([
        (0, 0, 0),
        (1, 1, np.nan),
        (2, np.inf, 2)
    ])

    result = evaluate_tracking(truth, pred)

    assert result["coverage_pct"] == 25
    assert result["missing_frames"] == [1, 2, 3]
    assert result["rmse_px"] == 0


def test_reconstruction_metrics():

    truth = track([
        (0, 0, 0),
        (1, 1, 1),
        (2, 2, 2)
    ])

    clean = track([
        (0, 0, 0)
    ])

    pred = track([
        (0, 0, 0),
        (1, 4, 5)
    ])

    result = evaluate_tracking(
        truth,
        pred,
        cleaned_reference=clean
    )

    assert result["reconstruction_target_frames"] == 2
    assert result["reconstructed_frames"] == [1]
    assert result["recovery_pct"] == 50
    assert result["reconstruction_rmse_px"] == 5
    assert result["observed_rmse_px"] == 0


def test_no_predictions():

    truth = track([
        (0, 0, 0)
    ])

    empty = track([])

    result = evaluate_tracking(
        truth,
        empty,
        cleaned_reference=empty
    )

    assert result["rmse_px"] is None
    assert result["reconstruction_rmse_px"] is None
    assert result["recovery_pct"] == 0
    assert result["coverage_pct"] == 0


def test_duplicate_and_unknown_frames():

    truth = track([
        (0, 0, 0)
    ])

    with pytest.raises(ValueError, match="Duplicate"):

        evaluate_tracking(
            truth,
            track([
                (0, 0, 0),
                (0, 1, 1)
            ])
        )

    with pytest.raises(ValueError, match="unknown"):

        evaluate_tracking(
            truth,
            track([
                (1, 0, 0)
            ])
        )


def test_load_ground_truth(tmp_path):

    path = tmp_path / "ground_truth.json"

    path.write_text(json.dumps({
        "coordinate_system": "image_pixels",
        "total_frames": 1,
        "frames": [
            {
                "frame": 0,
                "ball_x_px": 10,
                "ball_y_px": 20
            }
        ]
    }))

    truth = load_ground_truth(path)

    assert truth.iloc[0].tolist() == [0, 10, 20]

