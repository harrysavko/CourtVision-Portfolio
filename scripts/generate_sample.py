import json
import math
from pathlib import Path

OUTPUT = Path("public_sample")
OUTPUT.mkdir(exist_ok=True)

FPS = 30.0
FRAMES = 214
MATCH_ID = "synthetic_match_001"

# Simulated court-to-image coordinate mapping
def pixel(x, y):
    return 400 + 100 * x, 130 + 35 * y


# Generate the 14 court calibration points
court_points = [
    (0, 0), (10.97, 0),
    (0, 23.77), (10.97, 23.77),
    (1.37, 0), (1.37, 23.77),
    (9.60, 0), (9.60, 23.77),
    (1.37, 5.485), (9.60, 5.485),
    (1.37, 18.285), (9.60, 18.285),
    (5.485, 5.485), (5.485, 18.285)
]

calibration = {
    "court_keypoints": [
        value
        for point in court_points
        for value in pixel(*point)
    ],
    "player_ids": [1, 2]
}


def player_position(player, frame):
    t = frame / FPS

    if player == 1:
        return pixel(
            5.5 + 2 * math.sin(2 * t),
            3.5 + 0.5 * math.cos(t)
        )

    return pixel(
        5.5 + 2 * math.cos(2 * t),
        20 + 0.5 * math.sin(t)
    )


players = []
ball = []
ground_truth = []
shot_frames = [10, 55, 100, 145, 190]

for frame in range(FRAMES):
    detections = {}

    for player in [1, 2]:
        x, y = player_position(player, frame)

        detections[str(player)] = [
            x - 25, y - 100,
            x + 25, y
        ]

    players.append(detections)

    # Simulate the ball traveling between players
    phase = (frame - 10) / 45
    progress = (1 - math.cos(math.pi * phase)) / 2

    x1, y1 = player_position(1, frame)
    x2, y2 = player_position(2, frame)

    bx = x1 + progress * (x2 - x1)
    by = y1 + progress * (y2 - y1) - 50

    # Preserve true coordinates before corrupting detections
    ground_truth.append({
        "frame": frame,
        "timestamp_seconds": frame / FPS,
        "ball_x_px": bx,
        "ball_y_px": by,
        "player_1_x_px": x1,
        "player_1_y_px": y1,
        "player_2_x_px": x2,
        "player_2_y_px": y2
    })

    # Introduce short and long missing-data gaps
    if frame in [25, 26] or 115 <= frame <= 124:
        ball.append({})
        continue

    # Introduce an isolated tracking outlier
    if frame == 70:
        bx, by = 100, 100

    ball.append({
        "1": [bx - 4, by - 4, bx + 4, by + 4]
    })


tracking = {
    "match_id": MATCH_ID,
    "fps": FPS,
    "width": 1920,
    "height": 1080,
    "total_frames": FRAMES,
    "duration_seconds": FRAMES / FPS,
    "player_detections": players,
    "ball_detections": ball
}

events = {
    "match_id": MATCH_ID,
    "fps": FPS,
    "shot_frames": shot_frames
}

datasets = {
    "sample_tracking.json": tracking,
    "court_calibration.json": calibration,
    "shot_events.json": events,
    "ground_truth.json": {
        "match_id": MATCH_ID,
        "fps": FPS,
        "total_frames": FRAMES,
        "coordinate_system": "image_pixels",
        "frames": ground_truth
    }
}

for filename, content in datasets.items():
    with open(OUTPUT / filename, "w") as file:
        json.dump(content, file, indent=2)

print("Synthetic tennis dataset generated successfully.")
print(f"Frames: {FRAMES}")
print(f"Candidate shots: {len(shot_frames)}")
print(f"Saved to: {OUTPUT}")

