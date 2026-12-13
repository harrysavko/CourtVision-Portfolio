"""Experimental CPU adapter for the pinned WASB implementation."""

from pathlib import Path
import hashlib
import json
import math

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from .vendor_wasb.hrnet import HRNet


ROOT = Path(__file__).resolve().parent

WIDTH = 512
HEIGHT = 288
FRAMES = 3

NORMALIZE = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def sha256_file(path):
    """Calculate a file fingerprint without modifying it."""
    digest = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            digest.update(block)

    return digest.hexdigest()


class ConfigDict(dict):
    """Support dictionary and attribute-style configuration access."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def build_wasb():
    """Build the upstream architecture on CPU."""
    with (ROOT / "wasb_config.json").open() as f:
        config = json.load(f, object_hook=ConfigDict)

    return HRNet(config).cpu().eval()


def load_wasb(checkpoint_path, expected_sha256):
    """Load a previously verified checkpoint using restricted loading."""
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    actual = sha256_file(checkpoint_path)

    if actual != expected_sha256.lower():
        raise RuntimeError("Checkpoint fingerprint mismatch")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(checkpoint, dict):
        raise TypeError("Unexpected checkpoint structure")

    if "model_state_dict" not in checkpoint:
        raise KeyError("Missing model_state_dict")

    state = checkpoint["model_state_dict"]

    if not isinstance(state, dict) or not state:
        raise TypeError("Invalid model state dictionary")

    if all(key.startswith("module.") for key in state):
        state = {
            key.removeprefix("module."): value
            for key, value in state.items()
        }

    model = build_wasb()

    model.load_state_dict(state, strict=True)

    return model.eval()


def affine_matrices(original_w, original_h):
    """Reproduce the centered upstream affine geometry."""
    if original_w <= 0 or original_h <= 0:
        raise ValueError("Invalid original dimensions")

    scale = WIDTH / max(original_w, original_h)

    forward = np.array([
        [
            scale,
            0.0,
            WIDTH / 2 - scale * original_w / 2,
        ],
        [
            0.0,
            scale,
            HEIGHT / 2 - scale * original_h / 2,
        ],
    ], dtype=np.float64)

    inverse = cv2.invertAffineTransform(forward)

    return forward, inverse


def preprocess_triplet(frames):
    """Convert three chronological BGR frames into a CPU tensor."""
    if len(frames) != FRAMES:
        raise ValueError("Exactly three frames required")

    first = frames[0]

    if first.ndim != 3 or first.shape[2] != 3:
        raise ValueError("Expected BGR images")

    original_h, original_w = first.shape[:2]

    forward, inverse = affine_matrices(
        original_w, original_h
    )

    tensors = []

    for frame in frames:
        if frame.shape != first.shape:
            raise ValueError("Frame dimensions changed")

        if frame.dtype != np.uint8:
            raise TypeError("Expected uint8 footage")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        warped = cv2.warpAffine(
            rgb,
            forward,
            (WIDTH, HEIGHT),
            flags=cv2.INTER_LINEAR,
        )

        tensors.append(
            NORMALIZE(Image.fromarray(warped))
        )

    tensor = torch.cat(tensors, dim=0).unsqueeze(0)

    if tensor.shape != (1, 9, HEIGHT, WIDTH):
        raise RuntimeError("Unexpected temporal tensor shape")

    return tensor, inverse


def decode_heatmap(
    heatmap,
    inverse,
    original_w,
    original_h,
    threshold=0.5,
):
    """Decode all valid connected components from a probability map."""
    heatmap = np.asarray(heatmap, dtype=np.float32)

    if heatmap.shape != (HEIGHT, WIDTH):
        raise ValueError("Unexpected heatmap dimensions")

    if not np.isfinite(heatmap).all():
        raise ValueError("Nonfinite heatmap values")

    if heatmap.min() < 0 or heatmap.max() > 1:
        raise ValueError("Expected sigmoid probabilities")

    if not 0 < threshold < 1:
        raise ValueError("Invalid heatmap threshold")

    binary = (heatmap > threshold).astype(np.uint8)

    count, labels = cv2.connectedComponents(binary)

    candidates = []

    for component in range(1, count):
        ys, xs = np.where(labels == component)

        weights = heatmap[ys, xs].astype(np.float64)
        mass = float(weights.sum())

        if mass <= 0:
            continue

        model_x = float(np.sum(xs * weights) / mass)
        model_y = float(np.sum(ys * weights) / mass)

        original_xy = inverse @ np.array([
            model_x, model_y, 1.0
        ])

        x, y = map(float, original_xy)

        if not (0 <= x < original_w):
            continue

        if not (0 <= y < original_h):
            continue

        candidates.append({
            "x": x,
            "y": y,
            "heatmap_mass": mass,
            "peak_probability": float(weights.max()),
            "component_pixels": int(len(weights)),
            "model_x": model_x,
            "model_y": model_y,
        })

    candidates.sort(
        key=lambda c: c["heatmap_mass"],
        reverse=True,
    )

    return candidates


def predict_triplet(
    model,
    frames,
    frame_indices,
    threshold=0.5,
):
    """Return frame-aligned raw detections and all candidates."""
    if len(frame_indices) != FRAMES:
        raise ValueError("Three frame indices required")

    frame_indices = list(map(int, frame_indices))

    start = frame_indices[0]

    if frame_indices != list(range(start, start + FRAMES)):
        raise ValueError("Frame indices must be consecutive")

    if start < 0:
        raise ValueError("Frame indices must be nonnegative")

    if any(p.device.type != "cpu" for p in model.parameters()):
        raise ValueError("Controlled inference requires CPU")

    original_h, original_w = frames[0].shape[:2]

    tensor, inverse = preprocess_triplet(frames)

    model.eval()

    with torch.inference_mode():
        output = model(tensor)
        logits = output[0]

        if logits.shape != (1, FRAMES, HEIGHT, WIDTH):
            raise RuntimeError("Unexpected model output shape")

        if not torch.isfinite(logits).all():
            raise RuntimeError("Model produced nonfinite logits")

        maps = logits.sigmoid()[0].cpu().numpy()

    predictions = []

    for frame_index, heatmap in zip(frame_indices, maps):
        candidates = decode_heatmap(
            heatmap,
            inverse,
            original_w,
            original_h,
            threshold,
        )

        best = candidates[0] if candidates else None

        predictions.append({
            "frame": frame_index,
            "detected": best is not None,
            "x": best["x"] if best else math.nan,
            "y": best["y"] if best else math.nan,
            "score": (
                best["heatmap_mass"]
                if best else math.nan
            ),
            "peak_probability": (
                best["peak_probability"]
                if best else math.nan
            ),
            "candidate_count": len(candidates),
            "candidates": candidates,
        })

    return predictions
