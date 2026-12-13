import pickle
import json
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
STUBS = ROOT / "reference_ai" / "tracker_stubs"
VIDEO = ROOT / "reference_ai" / "input_videos" / "input_video.mp4"

# Read locally generated AI detections
with open(STUBS / "new_player_detections.pkl", "rb") as f:
    players = pickle.load(f)

with open(STUBS / "new_ball_detections.pkl", "rb") as f:
    ball = pickle.load(f)

# Extract video metadata
video = cv2.VideoCapture(str(VIDEO))

if not video.isOpened():
    raise ValueError("Unable to open input video")

fps = video.get(cv2.CAP_PROP_FPS)
width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

video.release()

if fps <= 0 or len(players) != len(ball):
    raise ValueError("Invalid FPS or mismatched detection counts")

# Create structured dataset
data = {
    "match_id": "sample_match_001",
    "fps": fps,
    "width": width,
    "height": height,
    "total_frames": len(players),
    "duration_seconds": len(players) / fps,
    "player_detections": players,
    "ball_detections": ball
}

# Save JSON
output_path = ROOT / "data" / "sample_tracking.json"

with open(output_path, "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)

# Report extraction statistics
detected = sum(1 for frame in ball if 1 in frame)

print("Export complete!")
print(f"Total frames: {len(players)}")
print(f"FPS: {fps}")
print(f"Resolution: {width}x{height}")
print(f"Ball detected: {detected} frames")
print(f"Missing detections: {len(ball) - detected}")
print(f"Detection rate: {100 * detected / len(ball):.2f}%")
print(f"Saved to: {output_path}")
