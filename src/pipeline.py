import argparse
import json
import time
from pathlib import Path

from src.extract import extract_tracking_data

from src.transform import (
    transform_ball_detections,
    remove_ball_outliers,
    interpolate_ball_gaps,
    transform_player_detections,
    smooth_player_positions,
    calculate_player_movement,
    calculate_shot_statistics,
    summarize_players,
    summarize_data_quality
)

from src.load import load_results


def run_pipeline(data_dir="public_sample", output_dir="output"):
    """Execute the complete CourtVision ETL pipeline."""

    start_time = time.perf_counter()
    data_dir = Path(data_dir)

    print("Starting CourtVision ETL pipeline")

    # EXTRACT
    print("\n[1/3] Extracting data...")

    data = extract_tracking_data(
        data_dir / "sample_tracking.json"
    )

    with open(data_dir / "court_calibration.json") as f:
        calibration = json.load(f)

    with open(data_dir / "shot_events.json") as f:
        events = json.load(f)

    print(f"Extracted {data['total_frames']} frames")

    # TRANSFORM
    print("\n[2/3] Transforming data...")

    ball = transform_ball_detections(data)
    ball = remove_ball_outliers(ball)
    ball = interpolate_ball_gaps(ball)

    players = transform_player_detections(data, calibration)
    players = smooth_player_positions(players)
    players = calculate_player_movement(players)

    shots = calculate_shot_statistics(
        data, calibration, events, ball
    )

    summary = summarize_players(players, shots)

    quality = summarize_data_quality(
        data, ball, players, shots
    )

    # LOAD
    print("\n[3/3] Loading results...")

    load_results(
        ball, players, shots,
        summary, quality, output_dir
    )

    elapsed = time.perf_counter() - start_time

    print("\nPipeline completed successfully!")
    print(f"Frames processed: {len(ball)}")
    print(f"Player records: {len(players)}")
    print(f"Candidate shots: {len(shots)}")
    print(f"Ball coverage: {quality['usable_detection_rate_pct']}%")
    print(f"Elapsed time: {elapsed:.3f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="CourtVision ETL Pipeline"
    )

    parser.add_argument("--data-dir", default="public_sample")
    parser.add_argument("--output-dir", default="output")

    args = parser.parse_args()

    run_pipeline(args.data_dir, args.output_dir)
    