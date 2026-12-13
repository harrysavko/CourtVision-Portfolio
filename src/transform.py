import math
import pandas as pd
import numpy as np
import cv2


def validate_bbox(bbox, width, height):
    """Check whether a bounding box is valid."""

    if not isinstance(bbox, (list, tuple)):
        return False

    if len(bbox) != 4:
        return False

    if not all(
        isinstance(v, (int, float)) and math.isfinite(v)
        for v in bbox
    ):
        return False

    x1, y1, x2, y2 = bbox

    return (
        0 <= x1 < x2 <= width
        and 0 <= y1 < y2 <= height
    )


def bbox_center(bbox):
    """Calculate the center of a bounding box."""

    x1, y1, x2, y2 = bbox

    return (x1 + x2) / 2, (y1 + y2) / 2


def bbox_foot_position(bbox):
    """Calculate the bottom-center of a player box."""

    x1, y1, x2, y2 = bbox

    return (x1 + x2) / 2, y2

def transform_ball_detections(data):
    """Convert raw ball detections into frame-level records."""

    records = []

    for frame_num, detections in enumerate(
        data["ball_detections"]
    ):
        bbox = detections.get("1")

        valid = validate_bbox(
            bbox, data["width"], data["height"]
        )

        if valid:
            x, y = bbox_center(bbox)
        else:
            x, y = None, None

        records.append({
            "match_id": data["match_id"],
            "frame": frame_num,
            "timestamp": frame_num / data["fps"],
            "ball_x": x,
            "ball_y": y,
            "detected": valid
        })

    return pd.DataFrame(records)

def remove_ball_outliers(df, max_jump=150):
    """Remove isolated, unusually large ball position jumps."""

    df = df.copy()

    previous_distance = (
        (df["ball_x"] - df["ball_x"].shift(1)) ** 2
        + (df["ball_y"] - df["ball_y"].shift(1)) ** 2
    ) ** 0.5

    next_distance = (
        (df["ball_x"] - df["ball_x"].shift(-1)) ** 2
        + (df["ball_y"] - df["ball_y"].shift(-1)) ** 2
    ) ** 0.5

    neighbor_distance = (
        (df["ball_x"].shift(1) - df["ball_x"].shift(-1)) ** 2
        + (df["ball_y"].shift(1) - df["ball_y"].shift(-1)) ** 2
    ) ** 0.5

    outliers = (
        (previous_distance > max_jump)
        & (next_distance > max_jump)
        & (neighbor_distance <= max_jump)
    )

    df["outlier"] = outliers

    df.loc[outliers, ["ball_x", "ball_y"]] = float("nan")

    return df

def interpolate_ball_gaps(df, max_gap=3):
    """Interpolate only short, bounded gaps in ball tracking."""

    df = df.copy()

    columns = ["ball_x", "ball_y"]

    missing = df[columns].isna().any(axis=1)

    groups = missing.ne(missing.shift()).cumsum()
    gap_sizes = missing.groupby(groups).transform("sum")

    interpolated = df[columns].interpolate(
        method="linear",
        limit_area="inside"
    )

    fill_mask = (
        missing
        & (gap_sizes <= max_gap)
        & interpolated.notna().all(axis=1)
    )

    df.loc[fill_mask, columns] = interpolated.loc[fill_mask, columns]

    df["interpolated"] = fill_mask
    df["usable"] = df[columns].notna().all(axis=1)

    return df

def calculate_homography(calibration):
    """Map image coordinates to court coordinates in meters."""

    width = 10.97
    length = 23.77
    alley = 1.37
    service = 5.485

    source = np.array(
        calibration["court_keypoints"],
        dtype=np.float32
    ).reshape(-1, 2)

    destination = np.array([
        [0, 0],
        [width, 0],
        [0, length],
        [width, length],
        [alley, 0],
        [alley, length],
        [width - alley, 0],
        [width - alley, length],
        [alley, service],
        [width - alley, service],
        [alley, length - service],
        [width - alley, length - service],
        [width / 2, service],
        [width / 2, length - service]
    ], dtype=np.float32)

    matrix, mask = cv2.findHomography(
        source, destination, cv2.RANSAC, 0.5
    )

    if matrix is None:
        raise ValueError("Court calibration failed")

    return matrix


def project_to_court(x, y, matrix):
    """Convert a pixel position into estimated meters."""

    point = np.array([[[x, y]]], dtype=np.float32)

    result = cv2.perspectiveTransform(point, matrix)

    return tuple(result[0][0].tolist())

def transform_player_detections(data, calibration):
    """Extract competing players and calculate court positions."""

    matrix = calculate_homography(calibration)
    records = []

    for frame_num, detections in enumerate(
        data["player_detections"]
    ):
        for player_id in calibration["player_ids"]:

            bbox = detections.get(str(player_id))

            valid = validate_bbox(
                bbox, data["width"], data["height"]
            )

            if valid:
                pixel_x, pixel_y = bbox_foot_position(bbox)

                court_x, court_y = project_to_court(
                    pixel_x, pixel_y, matrix
                )
            else:
                pixel_x, pixel_y = None, None
                court_x, court_y = None, None

            records.append({
                "match_id": data["match_id"],
                "frame": frame_num,
                "timestamp": frame_num / data["fps"],
                "player_id": player_id,
                "pixel_x": pixel_x,
                "pixel_y": pixel_y,
                "court_x_m": court_x,
                "court_y_m": court_y,
                "detected": valid
            })

    return pd.DataFrame(records)

def calculate_player_movement(df):
    """Calculate player displacement and movement speed."""

    df = df.copy()

    df = df.sort_values(
        ["match_id", "player_id", "frame"]
    ).reset_index(drop=True)

    groups = df.groupby(["match_id", "player_id"])

    dx = groups["court_x_m"].diff()
    dy = groups["court_y_m"].diff()
    dt = groups["timestamp"].diff()
    frame_gap = groups["frame"].diff()

    valid = (
        (dt > 0)
        & (frame_gap == 1)
        & dx.notna()
        & dy.notna()
    )

    df["distance_m"] = (
        (dx ** 2 + dy ** 2) ** 0.5
    ).where(valid)

    df["speed_kmh"] = (
        df["distance_m"] / dt * 3.6
    ).where(valid)

    return df
    
def smooth_player_positions(df, window=7):
    """Reduce noise in estimated player court positions."""

    df = df.copy()

    df = df.sort_values(
        ["match_id", "player_id", "frame"]
    ).reset_index(drop=True)

    df["raw_court_x_m"] = df["court_x_m"]
    df["raw_court_y_m"] = df["court_y_m"]

    columns = ["court_x_m", "court_y_m"]

    for _, group in df.groupby(["match_id", "player_id"]):

        valid = group[columns].notna().all(axis=1)

        breaks = (
            (~valid)
            | (~valid.shift(1, fill_value=False))
            | group["frame"].diff().ne(1)
        )

        segments = breaks.cumsum()

        for _, segment in group.loc[valid].groupby(segments):

            smoothed = segment[columns].rolling(
                window=window,
                center=True,
                min_periods=1
            ).mean()

            df.loc[segment.index, columns] = smoothed

    return df

def calculate_shot_statistics(data, calibration, events, ball_df):
    """Calculate estimated statistics for candidate shot events."""

    if events["match_id"] != data["match_id"]:
        raise ValueError("Shot event match ID mismatch")

    if not math.isclose(events["fps"], data["fps"]):
        raise ValueError("Shot event FPS mismatch")

    matrix = calculate_homography(calibration)
    fps = data["fps"]
    frames = sorted(set(events["shot_frames"]))

    ball = ball_df.set_index("frame")
    records = []

    for i, start in enumerate(frames):

        if not 0 <= start < data["total_frames"]:
            raise ValueError("Invalid shot frame")

        end = frames[i + 1] if i + 1 < len(frames) else None

        hitting_player = None
        duration = None
        distance = None
        speed = None
        coverage = None

        start_ball = ball.loc[start]

        # Estimate which player hit the ball
        if start_ball["usable"]:

            bx = start_ball["ball_x"]
            by = start_ball["ball_y"]

            candidates = []

            for player_id in calibration["player_ids"]:

                bbox = data["player_detections"][start].get(
                    str(player_id)
                )

                if validate_bbox(
                    bbox, data["width"], data["height"]
                ):
                    px, py = bbox_center(bbox)

                    # Normalize distance by player box height
                    score = math.hypot(
                        bx - px, by - py
                    ) / (bbox[3] - bbox[1])

                    candidates.append((score, player_id))

            candidates.sort()

            if candidates and candidates[0][0] <= 1.5:
                hitting_player = candidates[0][1]

        # Calculate statistics between consecutive hits
        if end is not None:

            duration = (end - start) / fps
            segment = ball.loc[start:end]
            coverage = float(segment["usable"].mean())

            end_ball = ball.loc[end]

            if (
                start_ball["usable"]
                and end_ball["usable"]
                and coverage >= 0.70
            ):
                x1, y1 = project_to_court(
                    start_ball["ball_x"],
                    start_ball["ball_y"],
                    matrix
                )

                x2, y2 = project_to_court(
                    end_ball["ball_x"],
                    end_ball["ball_y"],
                    matrix
                )

                distance = math.hypot(x2 - x1, y2 - y1)
                speed = distance / duration * 3.6

        records.append({
            "match_id": data["match_id"],
            "shot_id": i + 1,
            "start_frame": start,
            "end_frame": end,
            "timestamp": start / fps,
            "player_id": hitting_player,
            "duration_seconds": duration,
            "projected_distance_m": distance,
            "estimated_speed_kmh": speed,
            "tracking_coverage": coverage,
            "speed_available": speed is not None
        })

    return pd.DataFrame(records, columns=[
        "match_id", "shot_id", "start_frame", "end_frame",
        "timestamp", "player_id", "duration_seconds",
        "projected_distance_m", "estimated_speed_kmh",
        "tracking_coverage", "speed_available"
    ])

def summarize_players(players, shots):
    """Aggregate player movement and candidate shot statistics."""

    summary = players.groupby(
        ["match_id", "player_id"]
    ).agg(
        total_frames=("frame", "count"),
        detected_frames=("detected", "sum"),
        distance_m=("distance_m", lambda s: s.sum(min_count=1)),
        average_speed_kmh=("speed_kmh", "mean"),
        max_speed_kmh=("speed_kmh", "max")
    ).reset_index()

    summary["detection_rate_pct"] = (
        summary["detected_frames"]
        / summary["total_frames"] * 100
    )

    shot_counts = shots.groupby(
        ["match_id", "player_id"]
    ).size().reset_index(name="assigned_shots")

    summary = summary.merge(
        shot_counts,
        on=["match_id", "player_id"],
        how="left"
    )

    summary["assigned_shots"] = (
        summary["assigned_shots"].fillna(0).astype(int)
    )

    return summary.round(3)

def summarize_data_quality(data, ball, players, shots):
    """Report tracking coverage and data quality metrics."""

    return {
        "match_id": data["match_id"],
        "fps": data["fps"],
        "total_frames": data["total_frames"],
        "duration_seconds": data["total_frames"] / data["fps"],
        "original_ball_detections": int(ball["detected"].sum()),
        "ball_outliers_removed": int(ball["outlier"].sum()),
        "interpolated_frames": int(ball["interpolated"].sum()),
        "usable_ball_frames": int(ball["usable"].sum()),
        "missing_ball_frames": int((~ball["usable"]).sum()),
        "original_detection_rate_pct": round(
            float(ball["detected"].mean()) * 100, 2
        ),
        "usable_detection_rate_pct": round(
            float(ball["usable"].mean()) * 100, 2
        ),
        "player_records": len(players),
        "player_detection_rate_pct": round(
            float(players["detected"].mean()) * 100, 2
        ),
        "candidate_shots": len(shots),
        "assigned_shots": int(shots["player_id"].notna().sum()),
        "available_speed_estimates": int(
            shots["speed_available"].sum()
        )
    }


