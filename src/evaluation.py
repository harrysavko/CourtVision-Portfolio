
"""Evaluate ball positions against synthetic image-pixel ground truth."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

XY = ["ball_x", "ball_y"]


def _positions(df):
    """Return a numeric coordinate table indexed by unique frame ID."""
    table = df[["frame", *XY]].copy()

    frames = pd.to_numeric(
        table["frame"], errors="raise"
    ).to_numpy(dtype=float)

    if (
        not np.isfinite(frames).all()
        or (frames < 0).any()
        or (frames % 1 != 0).any()
    ):
        raise ValueError("Frame IDs must be nonnegative integers")

    table["frame"] = frames.astype(int)

    if table["frame"].duplicated().any():
        raise ValueError("Duplicate frame IDs")

    table[XY] = table[XY].apply(
        pd.to_numeric, errors="raise"
    ).astype(float)

    return table.set_index("frame").sort_index()


def _aligned(truth, predictions):
    positions = _positions(predictions)

    if not positions.index.isin(truth.index).all():
        raise ValueError("Prediction contains unknown frame IDs")

    return positions.reindex(truth.index).to_numpy(dtype=float)


def load_ground_truth(path):
    """Read synthetic ground truth and normalize coordinate names."""

    with Path(path).open() as f:
        data = json.load(f)

    if data["coordinate_system"] != "image_pixels":
        raise ValueError("Expected image-pixel ground truth")

    df = pd.DataFrame(data["frames"]).rename(columns={
        "ball_x_px": "ball_x",
        "ball_y_px": "ball_y"
    })

    table = _positions(df)

    if (
        len(table) != data["total_frames"]
        or list(table.index) != list(range(data["total_frames"]))
    ):
        raise ValueError(
            "Ground truth frame count or IDs do not match metadata"
        )

    if table.empty or not np.isfinite(table.to_numpy()).all():
        raise ValueError("Ground truth must contain finite positions")

    return table.reset_index()


def _errors(distances):
    """Calculate error metrics for available predictions."""

    if not len(distances):
        return {
            "rmse_px": None,
            "mae_px": None,
            "max_error_px": None
        }

    return {
        "rmse_px": float(np.sqrt(np.mean(distances ** 2))),
        "mae_px": float(np.mean(distances)),
        "max_error_px": float(np.max(distances)),
    }


def evaluate_tracking(
    ground_truth,
    predictions,
    *,
    cleaned_reference=None
):
    """Score finite XY pairs and evaluate reconstruction targets."""

    truth = _positions(ground_truth)
    actual = truth.to_numpy(dtype=float)

    if truth.empty or not np.isfinite(actual).all():
        raise ValueError("Ground truth must contain finite positions")

    predicted = _aligned(truth, predictions)
    valid = np.isfinite(predicted).all(axis=1)

    distances = np.full(len(truth), np.nan)

    distances[valid] = np.linalg.norm(
        predicted[valid] - actual[valid],
        axis=1
    )

    result = {
        "total_frames": len(truth),
        "usable_frames": int(valid.sum()),
        "coverage_pct": float(100 * valid.mean()),
        **_errors(distances[valid]),
        "missing_frames": truth.index[~valid].tolist(),
    }

    if cleaned_reference is not None:
        reference = _aligned(truth, cleaned_reference)

        observed = np.isfinite(reference).all(axis=1)
        target = ~observed
        recovered = target & valid

        reconstruction_errors = _errors(distances[recovered])

        result.update({
            "reconstruction_target_frames": int(target.sum()),
            "reconstructed_frames": truth.index[recovered].tolist(),
            "reconstruction_count": int(recovered.sum()),

            "recovery_pct": (
                float(100 * recovered.sum() / target.sum())
                if target.any()
                else None
            ),

            "reconstruction_rmse_px":
                reconstruction_errors["rmse_px"],

            "reconstruction_mae_px":
                reconstruction_errors["mae_px"],

            "reconstruction_max_error_px":
                reconstruction_errors["max_error_px"],

            "observed_rmse_px":
                _errors(distances[observed & valid])["rmse_px"],
        })

    return result
