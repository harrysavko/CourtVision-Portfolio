"""Verify the immutable Tracking V1 configuration."""

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

EXPECTED_SHA256 = (
    "e170666084d1d6823427b2a4918edd8a"
    "032e707cca08e73a1fe7c248371e3fa2"
)


def test_frozen_tracking_v1_configuration_integrity():
    config = ROOT / "configs" / "tracking_v1_frozen.json"

    assert config.is_file(), "Frozen configuration is missing"

    actual = hashlib.sha256(config.read_bytes()).hexdigest()

    assert actual == EXPECTED_SHA256, (
        f"Frozen configuration changed: {actual}"
    )
