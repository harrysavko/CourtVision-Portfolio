"""Manual, prediction-blind annotation of registered CourtVision windows."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
from scripts.annotate_ball import BallAnnotator, video_hash

REGISTRY = Path('output/independent_validation/footage_manifest.json')
REGISTRY_SHA = 'a0f96d4aed4325dd524d7fe36b7c7f15508f9c9a99bc8017c506a953ac77201c'


class WindowAnnotator(BallAnnotator):
    def __init__(self, spec, draft):
        self.video = Path(spec['video'])
        self.output = draft
        self.digest = video_hash(self.video)
        if self.digest != spec['sha256']:
            raise ValueError('Registered video fingerprint mismatch')
        self.first = spec['start_frame']
        self.last = spec['end_frame']
        self.total = self.last - self.first + 1
        if not 0 <= self.first <= self.last < spec['frames'] or self.total != spec['validation_frames']:
            raise ValueError('Invalid registered window')
        self.width, self.height, self.fps = spec['width'], spec['height'], spec['fps']
        self.cap = None
        self.reopen()
        self.display_width = min(1200, self.width)
        self.display_height = round(self.height * self.display_width / self.width)
        self.annotations = {}
        self.load()
        self.index = next((i for i in range(self.total) if i not in self.annotations), 0)
        self.zoomed = False
        self.crop = (0, 0, self.width, self.height)
        self.mouse_position = (self.display_width // 2, self.display_height // 2)
        self.frame = None
        print(f'Video: {self.video}\nOriginal frames: {self.first}–{self.last}\n'
              f'Window frames: 0–{self.total-1}\nLabeled: {len(self.annotations)}/{self.total}\n'
              f'Working annotations: {draft}\nNo model predictions loaded.')

    def reopen(self):
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(str(self.video))
        if not self.cap.isOpened():
            raise RuntimeError(f'Cannot open {self.video}')
        actual = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if actual != (self.width, self.height) or abs(self.cap.get(cv2.CAP_PROP_FPS) - self.fps) > .01:
            self.cap.release()
            raise ValueError('Video metadata mismatch')
        self.next_original = 0

    def read_frame(self):
        target = self.first + self.index
        # Decode sequentially, as inference did; never seek by approximate time.
        if target < self.next_original:
            self.reopen()
        while self.next_original <= target:
            ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError(f'Cannot decode original frame {self.next_original}')
            self.next_original += 1
        if frame.shape[:2] != (self.height, self.width):
            raise ValueError('Decoded resolution mismatch')
        self.frame = frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rally', required=True, choices=('independent_001', 'independent_002'))
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Explicitly resume the working annotation draft')
    args = parser.parse_args()
    if hashlib.sha256(REGISTRY.read_bytes()).hexdigest() != REGISTRY_SHA:
        raise SystemExit('STOP: registered footage manifest changed')
    registry = json.loads(REGISTRY.read_text())
    spec = registry['rallies'][args.rally]
    directory = REGISTRY.parent / args.rally
    draft = directory / 'annotations_working.csv'
    final = directory / 'annotations.csv'
    if final.exists():
        raise SystemExit(f'STOP: completed annotations already exist: {final}')
    if draft.exists() and not (args.resume or args.check_only):
        raise SystemExit('STOP: working draft exists. Use --resume to continue it explicitly.')
    annotator = WindowAnnotator(spec, draft)
    if args.check_only:
        try:
            for i in (0, annotator.total // 2, annotator.total - 1):
                annotator.index = i
                annotator.read_frame()
                print(f'Window frame {i}: original frame {annotator.first+i} decoded')
        finally:
            annotator.cap.release()
        print('CHECK PASSED. No annotation files written.')
        return
    annotator.run()
    if len(annotator.annotations) == annotator.total:
        # Publish a new immutable completed CSV; never replace an existing final.
        with final.open('xb') as f:
            f.write(draft.read_bytes())
        print(f'COMPLETE: {final}')
        print(f'SHA256: {video_hash(final)}')
    else:
        print('Incomplete draft saved. Use --resume to continue.')


if __name__ == '__main__':
    main()
