"""Dedicated behavioral tests for frozen CourtVision Tracking V1."""

import builtins
import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts import run_tracking_v1 as v1


def track(n, observations, source="primary"):
    """Create a synthetic window-local detection table."""
    df = pd.DataFrame({
        "frame": range(n),
        "ball_x": np.nan,
        "ball_y": np.nan,
        "confidence": np.nan,
        "source": "missing",
        "temporal_residual_px": np.nan,
    })

    for frame, (x, y, confidence) in observations.items():
        df.loc[frame, ["ball_x", "ball_y", "confidence"]] = [
            x, y, confidence
        ]
        df.loc[frame, "source"] = source

    return df


def candidates(rows):
    return pd.DataFrame(
        rows,
        columns=["frame", "ball_x", "ball_y", "confidence"],
    )


def test_fallback_fills_missing_without_replacement():
    primary = track(4, {
        0: (100, 200, 0.2),
        2: (120, 220, 0.3),
    })

    fallback = track(4, {
        0: (900, 900, 0.99),
        1: (110, 210, 0.8),
        2: (800, 800, 0.99),
    }, "fallback")

    original = primary.copy(deep=True)

    result = v1.fill_missing(primary, fallback)

    pd.testing.assert_frame_equal(primary, original)
    pd.testing.assert_frame_equal(
        result.loc[[0, 2]], original.loc[[0, 2]]
    )

    assert result.loc[1, "ball_x"] == 110
    assert result.loc[1, "ball_y"] == 210
    assert result.loc[1, "source"] == "fallback"
    assert result.loc[3, "source"] == "missing"

    assert v1.available(result).tolist() == [
        True, True, True, False
    ]


def test_fallback_rejects_frame_mismatch():
    primary = track(3, {})
    fallback = track(3, {}, "fallback")
    fallback.loc[1, "frame"] = 99

    with pytest.raises(ValueError, match="Frame mismatch"):
        v1.fill_missing(primary, fallback)


def test_temporal_selects_motion_consistent_actual_candidate():
    base = track(3, {
        0: (100, 100, 0.8),
        2: (120, 100, 0.8),
    })

    pool = candidates([
        (1, 125, 100, 0.99),
        (1, 112, 101, 0.02),
        (0, 900, 900, 0.99),
    ])

    original = base.copy(deep=True)

    result = v1.temporal_fill(
        base, pool, "temporal640"
    )

    assert result.loc[1, "ball_x"] == 112
    assert result.loc[1, "ball_y"] == 101
    assert result.loc[1, "confidence"] == pytest.approx(0.02)
    assert result.loc[1, "source"] == "temporal640"

    assert result.loc[
        1, "temporal_residual_px"
    ] == pytest.approx(np.sqrt(5))

    pd.testing.assert_frame_equal(base, original)
    pd.testing.assert_frame_equal(
        result.loc[[0, 2]], original.loc[[0, 2]]
    )


def test_temporal_requires_both_anchors():
    base = track(5, {
        1: (110, 100, 0.8),
        3: (130, 100, 0.8),
    })

    pool = candidates([
        (0, 100, 100, 0.9),
        (2, 120, 100, 0.9),
        (4, 140, 100, 0.9),
    ])

    result = v1.temporal_fill(
        base, pool, "temporal640"
    )

    assert v1.available(result).tolist() == [
        False, True, True, True, False
    ]


@pytest.mark.parametrize("residual,accepted", [
    (18.0, True),
    (18.01, False),
])
def test_temporal_residual_gate(residual, accepted):
    base = track(3, {
        0: (100, 100, 0.8),
        2: (120, 100, 0.8),
    })

    pool = candidates([
        (1, 110, 100 + residual, 0.9)
    ])

    result = v1.temporal_fill(
        base, pool, "temporal640"
    )

    assert bool(v1.available(result)[1]) == accepted


@pytest.mark.parametrize("margin,accepted", [
    (4.99, False),
    (5.0, True),
])
def test_temporal_ambiguity_margin(margin, accepted):
    base = track(3, {
        0: (100, 100, 0.8),
        2: (120, 100, 0.8),
    })

    pool = candidates([
        (1, 112, 100, 0.1),
        (1, 112 + margin, 100, 0.9),
    ])

    result = v1.temporal_fill(
        base, pool, "temporal640"
    )

    assert bool(v1.available(result)[1]) == accepted

    if accepted:
        assert result.loc[1, "ball_x"] == 112


def test_temporal_anchor_distance_and_no_anchor_promotion():
    base = track(9, {
        0: (100, 100, 0.9),
        8: (180, 100, 0.9),
    })

    pool = candidates([
        (3, 130, 100, 0.9),
        (4, 140, 100, 0.9),
        (5, 150, 100, 0.9),
    ])

    result = v1.temporal_fill(
        base, pool, "temporal640"
    )

    # Frame 4 is exactly four frames from both anchors.
    assert result.loc[4, "ball_x"] == 140

    # Frames 3 and 5 each have an anchor five frames away.
    assert not v1.available(result)[3]
    assert not v1.available(result)[5]

    # Recovering frame 4 must not create a new anchor.
    assert int(v1.available(result).sum()) == 3
    assert int(v1.available(base).sum()) == 2


def test_temporal_empty_candidate_pool():
    base = track(3, {
        0: (100, 100, 0.8),
        2: (120, 100, 0.8),
    })

    result = v1.temporal_fill(
        base, candidates([]), "temporal640"
    )

    pd.testing.assert_frame_equal(result, base)


@pytest.fixture
def cached_experiments(tmp_path):
    """Create four small, internally consistent detection caches."""
    root = tmp_path / "detections"

    names = {
        "primary": ("exp_640_c0025", 640, 0.025),
        "fallback": ("exp_768_c015", 768, 0.15),
        "weak640": ("exp_640_c001", 640, 0.01),
        "weak960": ("exp_960_c015", 960, 0.15),
    }

    observations = {
        "primary": {
            1: (100, 100, 0.4),
            11: (200, 100, 0.4),
        },
        "fallback": {
            1: (700, 700, 0.95),
            8: (170, 100, 0.7),
            11: (800, 800, 0.95),
        },
        "weak640": {
            4: (132, 100, 0.3),
        },
        "weak960": {
            3: (120, 100, 0.3),
            4: (130, 100, 0.3),
            5: (140, 100, 0.3),
        },
    }

    for name, (directory, imgsz, confidence) in names.items():
        folder = root / directory
        folder.mkdir(parents=True)

        meta = {
            "video_sha256": "synthetic-video",
            "weights_sha256": "synthetic-weights",
            "frames_processed": 12,
            "width": 1728,
            "height": 1080,
            "fps": 30.0,
            "ball_class": 0,
            "effective_device": "cpu",
            "ultralytics_version": "synthetic",
            "torch_version": "synthetic",
            "start_frame": 15,
            "requested_imgsz": imgsz,
            "confidence": confidence,
        }

        (folder / "metadata.json").write_text(
            json.dumps(meta)
        )

        df = track(12, observations[name])

        frame_df = df.rename(columns={
            "ball_x": "top_x",
            "ball_y": "top_y",
            "confidence": "top_confidence",
        })

        frame_df[[
            "frame", "top_x", "top_y", "top_confidence"
        ]].to_csv(
            folder / "frame_detections.csv", index=False
        )

        boxes = []

        for frame, (x, y, score) in observations[name].items():
            boxes.append({
                "frame": frame,
                "returned_order": 0,
                "class_id": 0,
                "confidence": score,
                "x1": x - 2,
                "y1": y - 2,
                "x2": x + 2,
                "y2": y + 2,
            })

        if name == "weak640":
            # A competing non-ball candidate must be excluded.
            boxes.append({
                "frame": 4,
                "returned_order": 1,
                "class_id": 1,
                "confidence": 0.99,
                "x1": 128,
                "y1": 98,
                "x2": 132,
                "y2": 102,
            })

        pd.DataFrame(boxes).to_csv(
            folder / "all_candidates.csv", index=False
        )

    return root


def test_fusion_priority_frozen_union_and_determinism(
    cached_experiments,
):
    _, variants = v1.fuse(
        cached_experiments, start_frame=15
    )

    assert set(variants) == {
        "primary640",
        "fusion_union",
        "fusion_temporal640",
        "fusion_temporal960",
        "fusion_temporal_both",
    }

    union = variants["fusion_union"]
    result = variants["fusion_temporal_both"]

    # Fallback cannot replace primary observations.
    assert union.loc[1, "ball_x"] == 100
    assert union.loc[11, "ball_x"] == 200
    assert union.loc[8, "source"] == "fallback"

    # Both temporal passes may recover frame 4.
    assert variants[
        "fusion_temporal640"
    ].loc[4, "ball_x"] == 132

    assert variants[
        "fusion_temporal960"
    ].loc[4, "ball_x"] == 130

    # The 640 candidate wins, regardless of residual advantage.
    assert result.loc[4, "ball_x"] == 132
    assert result.loc[4, "source"] == "temporal640"

    # The 960 pass supplies a different missing frame.
    assert result.loc[5, "ball_x"] == 140
    assert result.loc[5, "source"] == "temporal960"

    # Frame 3 must not use recovered frame 4 as its anchor.
    assert not v1.available(result)[3]

    # Every primary/fallback coordinate remains unchanged.
    observed = v1.available(union)

    pd.testing.assert_frame_equal(
        result.loc[observed],
        union.loc[observed],
    )

    assert int(v1.available(result).sum()) == 5

    # Repeating fusion must produce identical tables.
    _, repeated = v1.fuse(
        cached_experiments, start_frame=15
    )

    for name in variants:
        pd.testing.assert_frame_equal(
            variants[name], repeated[name]
        )


@pytest.mark.parametrize("key,value,error", [
    ("weights_sha256", "different", "metadata mismatch"),
    ("requested_imgsz", 999, "parameters mismatch"),
    ("start_frame", 16, "Start frame mismatch"),
])
def test_fusion_rejects_incompatible_metadata(
    cached_experiments, key, value, error
):
    path = (
        cached_experiments
        / "exp_960_c015"
        / "metadata.json"
    )

    meta = json.loads(path.read_text())
    meta[key] = value
    path.write_text(json.dumps(meta))

    with pytest.raises(ValueError, match=error):
        v1.fuse(cached_experiments, start_frame=15)


def test_loader_rejects_invalid_candidate_box(cached_experiments):
    path = (
        cached_experiments
        / "exp_640_c0025"
        / "all_candidates.csv"
    )

    df = pd.read_csv(path)
    df.loc[0, "x2"] = df.loc[0, "x1"] - 1
    df.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Invalid bounding boxes"):
        v1.load_experiment(cached_experiments, "primary")


@pytest.fixture
def fake_vision(monkeypatch):
    """Mock external vision libraries, not CourtVision logic."""
    empty_frames = set()

    class Tensor:
        def __init__(self, values):
            self.values = np.asarray(values)

        def cpu(self):
            return self

        def numpy(self):
            return self.values

    class Capture:
        def __init__(self, path):
            self.index = 0

        def isOpened(self):
            return True

        def get(self, key):
            return {
                1: 1728,
                2: 1080,
                3: 30.0,
            }[key]

        def read(self):
            if self.index >= 40:
                return False, None

            frame = self.index
            self.index += 1
            return True, frame

        def release(self):
            pass

    class Model:
        task = "detect"
        names = {0: "tennis ball", 1: "other"}
        overrides = {}

        def __init__(self, weights):
            self.predictor = SimpleNamespace(
                imgsz=None, device="cpu"
            )

        def predict(self, frame, **options):
            assert options["device"] == "cpu"

            self.predictor.imgsz = options["imgsz"]

            if frame in empty_frames:
                return [SimpleNamespace(boxes=None)]

            x = 100 + 2 * frame

            boxes = SimpleNamespace(
                xyxy=Tensor([
                    [398, 398, 402, 402],
                    [x - 2, 98, x + 2, 102],
                    [x + 98, 98, x + 102, 102],
                ]),
                conf=Tensor([0.99, 0.8, 0.3]),
                cls=Tensor([1, 0, 0]),
            )

            return [SimpleNamespace(boxes=boxes)]

    fake_cv2 = SimpleNamespace(
        VideoCapture=Capture,
        CAP_PROP_FRAME_WIDTH=1,
        CAP_PROP_FRAME_HEIGHT=2,
        CAP_PROP_FPS=3,
    )

    fake_torch = SimpleNamespace(
        __version__="synthetic",
        backends=SimpleNamespace(
            mps=SimpleNamespace(
                is_available=lambda: False
            )
        ),
    )

    fake_ultralytics = SimpleNamespace(
        __version__="synthetic",
        YOLO=Model,
    )

    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules, "ultralytics", fake_ultralytics
    )

    return empty_frames


def test_detector_class_filter_confidence_and_empty_frames(
    tmp_path, fake_vision
):
    video = tmp_path / "video.mp4"
    weights = tmp_path / "weights.pt"

    video.write_bytes(b"synthetic video")
    weights.write_bytes(b"synthetic weights")

    fake_vision.add(3)

    out = tmp_path / "detections"

    v1.detect(
        video, weights, out,
        conf=0.025,
        imgsz=640,
        start_frame=2,
        limit=3,
    )

    frames = pd.read_csv(out / "frame_detections.csv")
    boxes = pd.read_csv(out / "all_candidates.csv")

    assert frames["frame"].tolist() == [0, 1, 2]

    # The highest-confidence non-ball class is ignored.
    assert frames.loc[0, "top_x"] == 104
    assert frames.loc[0, "top_y"] == 100
    assert frames.loc[0, "top_confidence"] == pytest.approx(0.8)

    # Legacy selection remains distinct from top confidence.
    assert frames.loc[0, "legacy_x"] == 204

    # An empty detector response must remain missing.
    assert pd.isna(frames.loc[1, "top_x"])
    assert pd.isna(frames.loc[1, "top_y"])
    assert frames.loc[1, "candidate_count"] == 0

    # Every returned bounding box must remain cached.
    assert len(boxes) == 6
    assert set(boxes["class_id"]) == {0, 1}


def test_run_is_independent_of_ground_truth(
    tmp_path, monkeypatch, fake_vision
):
    """Run real orchestration with synthetic detector responses."""
    video = tmp_path / "video.mp4"
    weights = tmp_path / "weights.pt"

    video.write_bytes(b"synthetic video")
    weights.write_bytes(b"synthetic weights")

    rally = "synthetic_rally"

    rally_dir = tmp_path / rally
    rally_dir.mkdir()

    annotation = rally_dir / "annotations.csv"

    registry = tmp_path / "footage_manifest.json"

    registry.write_text(json.dumps({
        "configuration_sha256": v1.CONFIG_HASH,
        "selection_before_inference": True,
        "rallies": {
            rally: {
                "video": str(video),
                "sha256": v1.fingerprint(video),
                "start_frame": 2,
                "end_frame": 13,
                "frames": 40,
                "validation_frames": 12,
                "width": 1728,
                "height": 1080,
                "fps": 30.0,
            }
        },
    }))

    cfg = {"algorithm_id": "courtvision_tracking_v1"}

    real_builtin_open = builtins.open
    real_io_open = io.open

    def guard(original):
        def checked_open(file, *args, **kwargs):
            if isinstance(file, (str, os.PathLike)):
                name = Path(file).name.lower()

                if name in {
                    "annotations.csv",
                    "ground_truth.json",
                }:
                    raise AssertionError(
                        f"Inference accessed ground truth: {file}"
                    )

            return original(file, *args, **kwargs)

        return checked_open

    outputs = []

    for i, coordinate in enumerate([100, 999]):
        # Deliberately change annotations between runs.
        annotation.write_text(
            "frame,ball_x,ball_y\n"
            f"0,{coordinate},{coordinate}\n"
        )

        out = rally_dir / f"predictions_{i}"

        with monkeypatch.context() as patch:
            patch.setattr(
                builtins, "open", guard(real_builtin_open)
            )
            patch.setattr(
                io, "open", guard(real_io_open)
            )

            v1.run(cfg, weights, registry, rally, out)

        manifest = json.loads(
            (out / "prediction_manifest.json").read_text()
        )

        assert manifest["ground_truth_accessed"] is False
        assert manifest["counts"]["fused"] == 12

        # Verify retained observations remain unchanged.
        raw = pd.read_csv(out / "tracking_input.csv")
        clean = pd.read_csv(out / "tracking_clean.csv")
        final = pd.read_csv(out / "tracking_final.csv")

        retained = v1.available(clean)

        assert retained.any()

        for df in (clean, final):
            np.testing.assert_array_equal(
                df.loc[retained, v1.COORDS].to_numpy(),
                raw.loc[retained, v1.COORDS].to_numpy(),
            )

        outputs.append(out)

    # Compare actual prediction CSVs, excluding runtime metadata.
    first, second = outputs

    files = sorted(p.name for p in first.glob("*.csv"))

    assert files
    assert files == sorted(p.name for p in second.glob("*.csv"))

    for name in files:
        assert (
            (first / name).read_bytes()
            == (second / name).read_bytes()
        ), f"Prediction changed: {name}"
