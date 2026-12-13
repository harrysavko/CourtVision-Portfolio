import json
import math
from pathlib import Path


def extract_tracking_data(file_path):
    """Read and validate raw tennis tracking data."""

    file_path = Path(file_path)

    with file_path.open("r") as file:
        data = json.load(file)

    required_fields = [
        "match_id",
        "fps",
        "width",
        "height",
        "total_frames",
        "player_detections",
        "ball_detections"
    ]

    for field in required_fields:
        if field not in data:
            raise ValueError(f"Missing required field: {field}")

    if not math.isfinite(data["fps"]) or data["fps"] <= 0:
        raise ValueError("FPS must be positive and finite")

    if data["width"] <= 0 or data["height"] <= 0:
        raise ValueError("Invalid video dimensions")

    total_frames = data["total_frames"]

    if total_frames <= 0:
        raise ValueError("Dataset contains no frames")

    if len(data["player_detections"]) != total_frames:
        raise ValueError("Player frame count mismatch")

    if len(data["ball_detections"]) != total_frames:
        raise ValueError("Ball frame count mismatch")

    return data
