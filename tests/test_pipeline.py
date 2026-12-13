import json
from pathlib import Path

import pandas as pd
import pytest

from src.extract import extract_tracking_data
from src.transform import (
    validate_bbox,
    bbox_center,
    transform_ball_detections,
    remove_ball_outliers,
    interpolate_ball_gaps,
    calculate_player_movement
)
from src.load import load_results
from src.pipeline import run_pipeline


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "public_sample"


# TEST 1: Extraction
def test_extract_tracking_data():
    data = extract_tracking_data(
        DATA / "sample_tracking.json"
    )

    assert data["match_id"] == "synthetic_match_001"
    assert data["total_frames"] == 214
    assert data["fps"] == 30.0
    assert len(data["ball_detections"]) == 214


# TEST 2: Bounding box transformation
def test_bbox_center():
    bbox = [10, 20, 30, 40]

    assert validate_bbox(bbox, 100, 100)
    assert bbox_center(bbox) == (20, 30)


# TEST 3: Invalid or missing values
def test_invalid_bbox():
    assert not validate_bbox(None, 100, 100)
    assert not validate_bbox([], 100, 100)
    assert not validate_bbox([-5, 0, 20, 30], 100, 100)
    assert not validate_bbox([30, 20, 10, 40], 100, 100)


# TEST 4: Outlier rejection
def test_remove_ball_outliers():
    df = pd.DataFrame({
        "ball_x": [10.0, 500.0, 20.0],
        "ball_y": [10.0, 500.0, 20.0]
    })

    result = remove_ball_outliers(df)

    assert result["outlier"].sum() == 1
    assert pd.isna(result.loc[1, "ball_x"])


# TEST 5: Missing-value interpolation
def test_interpolate_ball_gaps():
    df = pd.DataFrame({
        "ball_x": [0, None, 20, None, None, None, None, 70],
        "ball_y": [0, None, 20, None, None, None, None, 70]
    })

    result = interpolate_ball_gaps(df, max_gap=3)

    assert result.loc[1, "ball_x"] == 10
    assert result["interpolated"].sum() == 1
    assert pd.isna(result.loc[4, "ball_x"])


# TEST 6: Player movement calculation
def test_player_movement():
    df = pd.DataFrame({
        "match_id": ["test", "test"],
        "player_id": [1, 1],
        "frame": [0, 1],
        "timestamp": [0.0, 1.0],
        "court_x_m": [0.0, 3.0],
        "court_y_m": [0.0, 4.0]
    })

    result = calculate_player_movement(df)

    assert result.loc[1, "distance_m"] == 5.0
    assert result.loc[1, "speed_kmh"] == pytest.approx(18.0)


# TEST 7: Loading
def test_load_results(tmp_path):
    sample = pd.DataFrame({
        "player_id": [1],
        "distance_m": [10.0]
    })

    quality = {"total_frames": 214}

    load_results(
        sample, sample, sample,
        sample, quality, tmp_path
    )

    saved = pd.read_csv(
        tmp_path / "player_summary.csv"
    )

    assert saved.loc[0, "player_id"] == 1
    assert saved.loc[0, "distance_m"] == 10.0

    with open(tmp_path / "data_quality.json") as f:
        assert json.load(f) == quality


# TEST 8: Complete ETL pipeline
def test_complete_pipeline(tmp_path):
    run_pipeline(DATA, tmp_path)

    ball = pd.read_csv(
        tmp_path / "ball_tracking.csv"
    )

    players = pd.read_csv(
        tmp_path / "player_tracking.csv"
    )

    shots = pd.read_csv(
        tmp_path / "shot_statistics.csv"
    )

    summary = pd.read_csv(
        tmp_path / "player_summary.csv"
    )

    with open(tmp_path / "data_quality.json") as f:
        quality = json.load(f)

    assert len(ball) == 214
    assert len(players) == 428
    assert len(shots) == 5
    assert len(summary) == 2

    assert quality["original_ball_detections"] == 202
    assert quality["interpolated_frames"] == 3
    assert quality["usable_ball_frames"] == 204
    assert quality["missing_ball_frames"] == 10
    