"""Local academic TrackNetV2 checkpoint adapter."""

import json
import sys
from pathlib import Path

import torch

from .adapter_v2 import sha256_file


BASE = (
    Path.home()
    / "Library/Application Support/CourtVision"
)

SOURCE = BASE / "third_party/tracknetv2/round_001"

WEIGHTS = BASE / "weights/tracknetv2/round_001"

CHECKPOINT = WEIGHTS / "tracknetv2_tennis_best.pth.tar"

CHECKPOINT_HASH = (
    "f9995157411550c9f5a829e6fa58d2d7c"
    "276912fa9b02e5509c199f91b37a51d"
)

UPSTREAM_COMMIT = "923462cacdeb3353b84ddebdedb3f4b7a8553b0f"

SOURCE_HASHES = {
    "tracknetv2_vendor/unet2d.py":
        "987ff91ad643c37199de2ee443e19044f7618704a37fa34797bb33a08e63ab29",
    "tracknetv2_vendor/unet2d_parts.py":
        "c47cc0bdf1ca88cdbea796dda43a9423eb03f8428abe67bd5d3c8a35e2f3c46b",
    "tracknetv2_vendor/__init__.py":
        "b6fe0938b98af85feadcd86eed38915345f950f1887f49dff4f5b1900609d87d",
    "tracknetv2.yaml":
        "07141ce259990fbf972875cd8e3b1ea26d8a9c72acf16493fdcf2428e8418e04",
    "LICENSE.md":
        "baacee1457206bea9c07ee9e515c2e56b0d6d06773f070718bd019c2e11db652",
    "source_manifest.json":
        "57eeeaef8513c9907262d819e041f0f1bd7a814c701dc9331c28e98a8319306c",
}

ARCHITECTURE = {
    "n_channels": 9,
    "n_classes": 3,
    "bilinear": True,
    "mode": "nearest",
    "halve_channel": False,
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_tracknet_sources():
    expected = {
        SOURCE / name: digest
        for name, digest in SOURCE_HASHES.items()
    }

    expected[CHECKPOINT] = CHECKPOINT_HASH

    manifest_path = WEIGHTS / "checkpoint_manifest.json"

    fingerprints = {}

    for line in (
        WEIGHTS / "fingerprints.sha256"
    ).read_text().splitlines():
        digest, name = line.split(maxsplit=1)

        require(
            name not in fingerprints,
            "Duplicate checkpoint fingerprint",
        )

        fingerprints[name] = digest

    require(
        set(fingerprints) == {
            CHECKPOINT.name,
            manifest_path.name,
        },
        "Unexpected checkpoint fingerprint entries",
    )

    require(
        fingerprints[CHECKPOINT.name] == CHECKPOINT_HASH,
        "Checkpoint fingerprint mismatch",
    )

    expected[manifest_path] = fingerprints[manifest_path.name]

    for path, digest in expected.items():
        require(
            path.is_file(),
            f"Missing input: {path}",
        )

        require(
            sha256_file(path) == digest,
            f"Fingerprint mismatch: {path}",
        )

    manifest = json.loads(manifest_path.read_text())

    require(
        manifest["checkpoint_sha256"] == CHECKPOINT_HASH,
        "Checkpoint manifest mismatch",
    )

    require(
        manifest["upstream_commit"] == UPSTREAM_COMMIT,
        "Unexpected upstream revision",
    )

    require(
        manifest["checkpoint_bytes"] == 45409423,
        "Unexpected checkpoint size",
    )

    require(
        CHECKPOINT.stat().st_size == 45409423,
        "Checkpoint file size mismatch",
    )

    require(
        manifest["architecture"] == {
            **ARCHITECTURE,
            "parameters": 11334147,
        },
        "Architecture manifest mismatch",
    )

    require(
        manifest["checkpoint_loading"]["weights_only"] is True
        and manifest["checkpoint_loading"]["strict"] is True,
        "Checkpoint loading manifest mismatch",
    )

    return expected


def load_tracknetv2(checkpoint_path, expected_sha256):
    """Load verified TrackNetV2 weights on CPU."""

    require(
        Path(checkpoint_path).resolve() == CHECKPOINT.resolve(),
        "Unexpected checkpoint path",
    )

    require(
        expected_sha256 == CHECKPOINT_HASH,
        "Unexpected checkpoint fingerprint",
    )

    verify_tracknet_sources()

    sys.path.insert(0, str(SOURCE))

    from tracknetv2_vendor import unet2d
    from tracknetv2_vendor import unet2d_parts

    require(
        Path(unet2d.__file__).resolve()
        == (SOURCE / "tracknetv2_vendor/unet2d.py").resolve(),
        "Unexpected TrackNetV2 import location",
    )

    require(
        Path(unet2d_parts.__file__).resolve()
        == (SOURCE / "tracknetv2_vendor/unet2d_parts.py").resolve(),
        "Unexpected TrackNetV2 parts location",
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    require(
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint,
        "Unexpected checkpoint structure",
    )

    state = checkpoint["model_state_dict"]

    require(
        isinstance(state, dict) and len(state) == 121,
        "Unexpected state dictionary",
    )

    require(
        all(
            torch.is_tensor(v)
            and bool(torch.isfinite(v).all())
            for v in state.values()
        ),
        "Invalid checkpoint tensors",
    )

    model = unet2d.TrackNetV2(
        **ARCHITECTURE
    ).cpu().eval()

    result = model.load_state_dict(
        state,
        strict=True,
    )

    require(
        not result.missing_keys
        and not result.unexpected_keys,
        "Strict checkpoint loading failed",
    )

    require(
        sum(p.numel() for p in model.parameters())
        == 11334147,
        "Unexpected parameter count",
    )

    require(
        not model.training
        and all(p.device.type == "cpu" for p in model.parameters()),
        "Unexpected model execution mode",
    )

    return model
