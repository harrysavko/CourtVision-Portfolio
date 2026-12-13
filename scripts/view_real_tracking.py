"""Synchronized visual comparison of real ball tracking results."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


VIDEO = Path(
    "reference_ai/input_videos/input_video.mp4"
)

RESULTS = Path(
    "output/real_validation/real_benchmark_frames.csv"
)

WINDOW = "CourtVision - Real Tracking Comparison"

PANEL_WIDTH = 560

# OpenCV uses BGR colors.
METHODS = [
    ("ground_truth", "Manual ground truth", (70, 220, 70)),
    ("raw", "Raw AI detections", (255, 150, 60)),
    ("original_etl", "Original ETL", (40, 220, 255)),
    ("reconstructed_v2", "Hybrid V2", (255, 130, 210)),
]


def point_at(df, index, prefix):
    x = float(df.at[index, f"{prefix}_x"])
    y = float(df.at[index, f"{prefix}_y"])

    if not np.isfinite([x, y]).all():
        return None

    return x, y


def make_panel(frame, df, index, method, name, color):
    height, width = frame.shape[:2]

    panel_height = round(height * PANEL_WIDTH / width)

    image = cv2.resize(
        frame,
        (PANEL_WIDTH, panel_height),
        interpolation=cv2.INTER_AREA,
    )

    sx = PANEL_WIDTH / width
    sy = panel_height / height

    # Draw only consecutive trajectory positions.
    # Never draw lines across unresolved gaps.
    for i in range(max(1, index - 12), index + 1):
        p1 = point_at(df, i - 1, method)
        p2 = point_at(df, i, method)

        if p1 is not None and p2 is not None:
            a = (round(p1[0] * sx), round(p1[1] * sy))
            b = (round(p2[0] * sx), round(p2[1] * sy))

            cv2.line(
                image, a, b, color, 1, cv2.LINE_AA
            )

    position = point_at(df, index, method)

    if position is not None:
        x = round(position[0] * sx)
        y = round(position[1] * sy)

        cv2.circle(
            image, (x, y), 8, color, 2, cv2.LINE_AA
        )

        cv2.drawMarker(
            image, (x, y), color,
            cv2.MARKER_CROSS, 23, 1
        )

    status = "MISSING" if position is None else "AVAILABLE"

    if method == "ground_truth":
        status = str(
            df.at[index, "ground_truth_status"]
        ).upper()

    elif position is not None:
        error = df.at[index, f"{method}_error_px"]

        if pd.notna(error):
            status = f"Error: {error:.2f} px"
        else:
            status = "UNEVALUATED"

    if method == "original_etl":
        if (
            position is not None
            and point_at(df, index, "raw") is None
        ):
            status = "INTERPOLATED | " + status

    if method == "reconstructed_v2":
        if bool(df.at[index, "reconstructed"]):
            status = "RECONSTRUCTED | " + status

    header = np.zeros(
        (48, PANEL_WIDTH, 3), dtype=np.uint8
    )

    cv2.putText(
        header, name, (10, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55, color, 1, cv2.LINE_AA
    )

    cv2.putText(
        header, status, (10, 39),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45, (225, 225, 225), 1, cv2.LINE_AA
    )

    return np.vstack([header, image])


def main():
    df = pd.read_csv(RESULTS).sort_values("frame")
    df = df.reset_index(drop=True)

    with VIDEO.open("rb") as f:
        digest = hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

    if not df["video_sha256"].eq(digest).all():
        raise ValueError("Video fingerprint mismatch")

    cap = cv2.VideoCapture(str(VIDEO))

    if not cap.isOpened():
        raise RuntimeError("Unable to open original video")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        cap.release()
        raise ValueError("Invalid video FPS")

    if (
        len(df) != total
        or df["frame"].tolist() != list(range(total))
    ):
        cap.release()
        raise ValueError("Video/results frame mismatch")

    index = 0
    loaded_index = -1
    frame = None
    playing = False

    print("=== COURTVISION TRACKING VIEWER ===")
    print("Space: play/pause")
    print("A/D: previous/next frame")
    print("J/L: backward/forward 10 frames")
    print("M: jump to next missing raw detection")
    print("R: restart")
    print("Q: quit")

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

    try:
        while True:
            if index != loaded_index:
                if index != loaded_index + 1:
                    if not cap.set(
                        cv2.CAP_PROP_POS_FRAMES, index
                    ):
                        raise RuntimeError(
                            f"Cannot seek to frame {index}"
                        )

                ok, frame = cap.read()

                if not ok:
                    raise RuntimeError(
                        f"Unable to read frame {index}"
                    )

                loaded_index = index

            panels = [
                make_panel(
                    frame, df, index,
                    method, name, color
                )
                for method, name, color in METHODS
            ]

            comparison = np.vstack([
                np.hstack(panels[:2]),
                np.hstack(panels[2:]),
            ])

            footer = np.zeros(
                (50, comparison.shape[1], 3),
                dtype=np.uint8
            )

            info = (
                f"Frame {index}/{total-1} | "
                f"{index/fps:.2f}s | "
                f"{'PLAYING' if playing else 'PAUSED'}"
            )

            cv2.putText(
                footer, info, (12, 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1, cv2.LINE_AA
            )

            cv2.putText(
                footer,
                "SPACE: play/pause | A/D: step | "
                "J/L: skip 10 | M: next miss | R: restart | Q: quit",
                (12, 39),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43, (190, 190, 190), 1, cv2.LINE_AA
            )

            cv2.imshow(
                WINDOW,
                np.vstack([comparison, footer])
            )

            delay = max(1, round(1000 / fps))

            key = cv2.waitKey(
                delay if playing else 30
            ) & 0xFF

            if key in (ord("q"), 27):
                break

            elif key == ord(" "):
                playing = not playing

            elif key == ord("d"):
                playing = False
                index = min(total - 1, index + 1)

            elif key == ord("a"):
                playing = False
                index = max(0, index - 1)

            elif key == ord("j"):
                playing = False
                index = max(0, index - 10)

            elif key == ord("l"):
                playing = False
                index = min(total - 1, index + 10)

            elif key == ord("m"):
                playing = False

                for i in range(index + 1, total):
                    if point_at(df, i, "raw") is None:
                        index = i
                        break

            elif key == ord("r"):
                playing = False
                index = 0

            elif playing:
                if index < total - 1:
                    index += 1
                else:
                    playing = False

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
