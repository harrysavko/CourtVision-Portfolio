"""Pure data-layer tests (no Streamlit needed)."""

from __future__ import annotations

import json
import shutil

import pandas as pd
import pytest

import data_layer as dl
import import_dataset


def test_synthetic_dataset_loads_and_passes_every_check():
    data = dl.load_dataset(dl.synthetic_spec())
    assert data.problems == []
    assert all(c.passed for c in data.checks), [c for c in data.checks if not c.passed]
    assert data.image_size == (1920, 1080)
    assert data.etl_parameters == dl.ETL_PARAMETERS


def test_quality_report_matches_csv_counts():
    data = dl.load_dataset(dl.synthetic_spec())
    ball = data.ball
    assert data.quality["original_ball_detections"] == int(ball["detected"].sum())
    assert data.quality["usable_ball_frames"] == int(ball["usable"].sum())
    assert data.quality["candidate_shots"] == len(data.shots)


def test_ball_status_covers_every_state():
    ball = pd.DataFrame({
        "detected":     [True,  False, True,  True,  False, False],
        "outlier":      [False, False, True,  True,  False, False],
        "interpolated": [False, True,  True,  False, False, False],
        "usable":       [True,  True,  True,  False, False, False],
    })
    assert dl.ball_status(ball).tolist() == [
        dl.OBSERVED, dl.INTERPOLATED, dl.REJECTED_INTERPOLATED, dl.REJECTED, dl.MISSING, dl.MISSING,
    ]


def test_runs_finds_contiguous_stretches():
    frames = pd.Series(range(8))
    mask = pd.Series([True, True, False, True, False, False, True, True])
    assert dl.runs(mask, frames) == [(0, 1), (3, 3), (6, 7)]


def test_public_mode_offers_only_synthetic(no_local_data):
    specs, problems = dl.discover_datasets()
    assert [s.id for s in specs] == ["synthetic"]
    assert problems == []


def _import_synthetic_copy(tmp_path, monkeypatch) -> tuple[dl.DatasetSpec, dict]:
    """Import a copy of the public outputs as if it were a private dataset."""
    source = tmp_path / "source"
    shutil.copytree(dl.SYNTHETIC_DATA_DIR, source)
    before = {p.name: dl.sha256_file(p) for p in source.iterdir()}
    local = tmp_path / "local_data"
    monkeypatch.setenv("COURTVISION_LOCAL_DATA_DIR", str(local))
    code = import_dataset.main([
        "--source", str(source), "--id", "demo", "--label", "Demo import",
        "--calibration", str(dl.SYNTHETIC_INPUT_DIR / dl.CALIBRATION_FILE),
        "--metadata", str(dl.SYNTHETIC_INPUT_DIR / "sample_tracking.json"),
        "--etl-transform", str(dl.ETL_TRANSFORM_PATH),
    ])
    assert code == 0
    assert {p.name: dl.sha256_file(p) for p in source.iterdir()} == before, "importer modified its source"
    specs, problems = dl.discover_datasets()
    assert problems == []
    spec = next(s for s in specs if s.id == "demo")
    return spec, json.loads((local / "demo" / dl.MANIFEST_NAME).read_text())


def test_importer_copies_only_etl_outputs_and_records_checksums(tmp_path, monkeypatch):
    spec, manifest = _import_synthetic_copy(tmp_path, monkeypatch)
    copied = sorted(p.name for p in spec.data_dir.iterdir())
    assert copied == sorted([*dl.ETL_FILES, dl.CALIBRATION_FILE, dl.MANIFEST_NAME])
    assert set(manifest["files"]) == set(dl.ETL_FILES)
    assert manifest["etl"]["matches_repository"] is True
    data = dl.load_dataset(spec)
    assert data.problems == []
    assert next(c for c in data.checks if c.name == "Checksums").passed


def test_modified_local_file_is_reported(tmp_path, monkeypatch):
    spec, _ = _import_synthetic_copy(tmp_path, monkeypatch)
    path = spec.data_dir / "shot_statistics.csv"
    path.write_text(path.read_text().replace("synthetic_match_001,1,", "synthetic_match_001,9,", 1))
    data = dl.load_dataset(spec)
    checksum = next(c for c in data.checks if c.name == "Checksums")
    assert not checksum.passed and "shot_statistics.csv" in checksum.detail
    assert any("Checksums check failed" in p for p in data.problems)


def test_missing_files_are_reported_not_fabricated(tmp_path):
    partial = tmp_path / "partial"
    partial.mkdir()
    shutil.copy(dl.SYNTHETIC_DATA_DIR / "ball_tracking.csv", partial)
    spec = dl.DatasetSpec(id="partial", label="Partial", kind="custom", data_dir=partial, calibration_path=None)
    data = dl.load_dataset(spec)
    assert data.players is None and data.shots is None and data.summary is None
    assert data.quality == {}
    assert any("player_tracking.csv" in p for p in data.problems)


@pytest.mark.parametrize("dataset_id", [i for i in ["original"]])
def test_private_dataset_matches_its_manifest(dataset_id):
    specs, _ = dl.discover_datasets()
    spec = next((s for s in specs if s.id == dataset_id), None)
    if spec is None:
        pytest.skip(f"private dataset '{dataset_id}' is not available on this machine")
    data = dl.load_dataset(spec)
    assert data.problems == []
    assert all(c.passed for c in data.checks), [c for c in data.checks if not c.passed]
