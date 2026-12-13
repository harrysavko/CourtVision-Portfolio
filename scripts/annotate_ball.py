"""Independent manual tennis ball annotation using OpenCV."""

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np


WINDOW = "CourtVision - Manual Ball Annotation"
FIELDS = ["frame", "ball_x", "ball_y", "status", "video_sha256"]
STATUSES = {"visible", "not_visible", "uncertain"}


def video_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class BallAnnotator:
    def __init__(self, video, tracking, output):
        self.output = output
        self.digest = video_hash(video)
        self.cap = cv2.VideoCapture(str(video))

        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video}")

        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)

        with tracking.open() as f:
            metadata = json.load(f)

        expected = (
            metadata["total_frames"],
            metadata["width"],
            metadata["height"],
        )

        actual = (self.total, self.width, self.height)

        if actual != expected:
            raise ValueError(
                f"Video/tracking mismatch: {actual} != {expected}"
            )

        if abs(self.fps - metadata["fps"]) > 0.01:
            raise ValueError("Video/tracking FPS mismatch")

        if len(metadata["ball_detections"]) != self.total:
            raise ValueError("Ball detection count mismatch")

        self.display_width = min(1200, self.width)
        self.display_height = round(
            self.height * self.display_width / self.width
        )

        self.annotations = {}
        self.load()

        self.index = next(
            (i for i in range(self.total)
             if i not in self.annotations),
            0,
        )

        self.zoomed = False
        self.crop = (0, 0, self.width, self.height)
        self.mouse_position = (
            self.display_width // 2,
            self.display_height // 2,
        )
        self.frame = None

        print(f"Video: {video}")
        print(f"Frames: {self.total}")
        print(f"Resolution: {self.width} x {self.height}")
        print(f"FPS: {self.fps}")
        print(f"SHA256: {self.digest}")
        print(f"Existing annotations: {len(self.annotations)}")
        print(f"Starting frame: {self.index}")
        print(f"Output: {self.output}")

    def load(self):
        if not self.output.exists():
            return

        with self.output.open(newline="") as f:
            reader = csv.DictReader(f)

            if reader.fieldnames != FIELDS:
                raise ValueError("Unexpected annotation CSV schema")

            for row in reader:
                if row["video_sha256"] != self.digest:
                    raise ValueError("Annotation video hash mismatch")

                i = int(row["frame"])

                if not 0 <= i < self.total:
                    raise ValueError(f"Invalid frame: {i}")

                if i in self.annotations:
                    raise ValueError(f"Duplicate annotation: {i}")

                status = row["status"]

                if status not in STATUSES:
                    raise ValueError(f"Invalid status: {status}")

                if status == "visible":
                    x = float(row["ball_x"])
                    y = float(row["ball_y"])

                    if not (
                        math.isfinite(x) and math.isfinite(y)
                        and 0 <= x < self.width
                        and 0 <= y < self.height
                    ):
                        raise ValueError(f"Invalid coordinates: {i}")
                elif row["ball_x"] or row["ball_y"]:
                    raise ValueError(
                        f"Unexpected coordinates: {i}"
                    )

                self.annotations[i] = row

    def save(self):
        self.output.parent.mkdir(parents=True, exist_ok=True)

        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                newline="",
                dir=self.output.parent,
                delete=False,
            ) as f:
                temp_path = Path(f.name)
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                writer.writeheader()

                for i in sorted(self.annotations):
                    writer.writerow(self.annotations[i])

            os.replace(temp_path, self.output)

        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

    def label(self, status, x="", y=""):
        self.annotations[self.index] = {
            "frame": self.index,
            "ball_x": x,
            "ball_y": y,
            "status": status,
            "video_sha256": self.digest,
        }

        self.save()

    def read_frame(self):
        if not self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.index):
            raise RuntimeError(f"Cannot seek to frame {self.index}")

        ok, frame = self.cap.read()

        if not ok:
            raise RuntimeError(f"Cannot read frame {self.index}")

        position = self.cap.get(cv2.CAP_PROP_POS_FRAMES)

        if abs(position - (self.index + 1)) > 0.5:
            raise RuntimeError("Unexpected video frame position")

        self.frame = frame

    def to_original(self, x, y):
        x0, y0, w, h = self.crop

        ox = x0 + (x + 0.5) * w / self.display_width - 0.5
        oy = y0 + (y + 0.5) * h / self.display_height - 0.5

        ox = np.clip(ox, 0, self.width - 1)
        oy = np.clip(oy, 0, self.height - 1)

        return round(float(ox), 2), round(float(oy), 2)

    def to_display(self, x, y):
        x0, y0, w, h = self.crop

        dx = (x - x0 + 0.5) * self.display_width / w - 0.5
        dy = (y - y0 + 0.5) * self.display_height / h - 0.5

        return round(dx), round(dy)

    def reset_zoom(self):
        self.zoomed = False
        self.crop = (0, 0, self.width, self.height)

    def toggle_zoom(self, x, y):
        if self.zoomed:
            self.reset_zoom()
            return

        ox, oy = self.to_original(x, y)

        w = max(1, self.width // 2)
        h = max(1, self.height // 2)

        x0 = int(np.clip(ox - w / 2, 0, self.width - w))
        y0 = int(np.clip(oy - h / 2, 0, self.height - h))

        self.crop = (x0, y0, w, h)
        self.zoomed = True

    def mouse_callback(self, event, x, y, flags, param):
        if not (
            0 <= x < self.display_width
            and 0 <= y < self.display_height
        ):
            return

        self.mouse_position = (x, y)

        if event == cv2.EVENT_LBUTTONDOWN:
            ox, oy = self.to_original(x, y)
            self.label("visible", ox, oy)

        elif event == cv2.EVENT_RBUTTONDOWN:
            self.toggle_zoom(x, y)

    def move(self, amount):
        new_index = max(
            0, min(self.total - 1, self.index + amount)
        )

        if new_index != self.index:
            self.index = new_index
            self.reset_zoom()
            self.read_frame()

    def draw(self):
        x0, y0, w, h = self.crop

        image = cv2.resize(
            self.frame[y0:y0+h, x0:x0+w],
            (self.display_width, self.display_height),
            interpolation=cv2.INTER_LINEAR,
        )

        row = self.annotations.get(self.index)
        status = row["status"] if row else "unannotated"

        if row and status == "visible":
            x, y = self.to_display(
                float(row["ball_x"]),
                float(row["ball_y"]),
            )

            if (
                0 <= x < self.display_width
                and 0 <= y < self.display_height
            ):
                cv2.circle(image, (x, y), 9, (0, 255, 0), 1)
                cv2.drawMarker(
                    image, (x, y), (0, 255, 0),
                    cv2.MARKER_CROSS, 19, 1
                )

        panel = np.zeros(
            (64, self.display_width, 3),
            dtype=np.uint8,
        )

        info = (
            f"Frame {self.index}/{self.total - 1} | "
            f"{status.upper()} | "
            f"Labeled {len(self.annotations)}/{self.total} | "
            f"Zoom {'2x' if self.zoomed else '1x'}"
        )

        cv2.putText(
            panel, info, (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.57, (100, 255, 100), 1, cv2.LINE_AA,
        )

        controls = (
            "Click: label | A/D: prev/next | V: invisible | "
            "U: uncertain | Z: zoom | R: clear | S: save | Q: quit"
        )

        cv2.putText(
            panel, controls, (10, 49),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43, (220, 220, 220), 1, cv2.LINE_AA,
        )

        return np.vstack([image, panel])

    def run(self):
        self.read_frame()

        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, self.mouse_callback)

        try:
            while True:
                cv2.imshow(WINDOW, self.draw())
                key = cv2.waitKey(30) & 0xFF

                if key in (ord("q"), 27):
                    break
                elif key == ord("d"):
                    self.move(1)
                elif key == ord("a"):
                    self.move(-1)
                elif key == ord("v"):
                    self.label("not_visible")
                elif key == ord("u"):
                    self.label("uncertain")
                elif key == ord("z"):
                    self.toggle_zoom(*self.mouse_position)
                elif key == ord("r"):
                    self.annotations.pop(self.index, None)
                    self.save()
                elif key == ord("s"):
                    self.save()
                    print("Saved annotations")

        finally:
            self.save()
            self.cap.release()
            cv2.destroyAllWindows()

        print(f"Saved {len(self.annotations)}/{self.total} frames")
        print(self.output)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--video", type=Path,
        default=Path("reference_ai/input_videos/input_video.mp4"),
    )
    parser.add_argument(
        "--tracking", type=Path,
        default=Path("data/sample_tracking.json"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path(
            "output/real_validation/sample_match_001_annotations.csv"
        ),
    )
    parser.add_argument("--check-only", action="store_true")

    args = parser.parse_args()

    if args.output.resolve() in {
        args.video.resolve(), args.tracking.resolve()
    }:
        parser.error("Output cannot overwrite an input file")

    annotator = BallAnnotator(
        args.video, args.tracking, args.output
    )

    if args.check_only:
        try:
            for i in (0, annotator.total // 2, annotator.total - 1):
                annotator.index = i
                annotator.read_frame()
                assert annotator.frame.shape[:2] == (
                    annotator.height, annotator.width
                )
                print(f"Frame {i}: decoded successfully")

            print("Video validation passed. No annotations modified.")
        finally:
            annotator.cap.release()
    else:
        annotator.run()


if __name__ == "__main__":
    main()
