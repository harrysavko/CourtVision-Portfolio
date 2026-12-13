"""Shared helpers for the dashboard tests.

Run from the repository root with the dashboard environment:

    python -m pytest dashboard/tests -q

Tests that need a private local dataset skip themselves when it is absent.
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np
import pytest

DASHBOARD_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DASHBOARD_DIR))

import data_layer as dl  # noqa: E402


def decode_array(value) -> np.ndarray:
    """Plotly JSON arrays may be lists or base64 typed arrays ({"dtype", "bdata"})."""
    if isinstance(value, dict) and "bdata" in value:
        data = np.frombuffer(base64.b64decode(value["bdata"]), dtype=np.dtype(value["dtype"]))
        shape = value.get("shape")
        if shape:
            dims = [int(s) for s in str(shape).split(",")] if not isinstance(shape, list) else shape
            data = data.reshape(dims)
        return data
    return np.asarray(value, dtype=object)


def chart_specs(at) -> list[dict]:
    """Every Plotly chart on the page as {"alt", "data", "layout"}."""
    out = []
    for element in at.get("plotly_chart"):
        spec = json.loads(element.proto.spec)
        out.append({"alt": element.proto.alt, "data": spec.get("data", []), "layout": spec.get("layout", {})})
    return out


def find_chart(at, alt_contains: str) -> dict | None:
    for spec in chart_specs(at):
        if alt_contains in spec["alt"]:
            return spec
    return None


@pytest.fixture
def no_local_data(tmp_path, monkeypatch):
    """Simulate the public deployment: no private datasets available."""
    empty = tmp_path / "no_local_data"
    empty.mkdir()
    monkeypatch.setenv("COURTVISION_LOCAL_DATA_DIR", str(empty))
    monkeypatch.delenv("COURTVISION_DATA_DIR", raising=False)
    return empty


def available_dataset_ids() -> list[str]:
    specs, _ = dl.discover_datasets()
    return [s.id for s in specs if s.id != "custom"]
