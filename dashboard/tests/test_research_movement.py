import hashlib
import json
from types import SimpleNamespace

import pytest

from research_movement import MovementError, load_summary


@pytest.fixture
def fixture(tmp_path):
    clip = SimpleNamespace(id="m1r1", kind="research", movement="batch/m1r1/movement.json")
    path = tmp_path / clip.movement
    path.parent.mkdir(parents=True)
    path.write_text('{"fixture": true}')
    p = dict(active_frames=5, assigned=5, position_samples=4, coverage=.8,
             position_status_counts={"observed":4,"edge_clipped":1},
             supported_intervals=3, supported_seconds=.12, observed_smoothed_path_m=2.5)
    entry = dict(clip_id=clip.id, folder=clip.id, active_frames=5,
                 summary=dict(near=p, far=dict(p), ball=dict(raw_samples=4, ray_samples=3,
                              ray_status_counts={"displayable":3,"outside_display":1,"missing":1})),
                 output_sha256={"movement.json":hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest = path.parent.parent / "batch_manifest.json"
    def save(entries):
        manifest.write_text(json.dumps(dict(schema="courtvision_multi_movement_batch_v1",clips=entries)))
    save([entry])
    return clip, path, entry, save


def test_summary(fixture, tmp_path):
    clip, _, _, _ = fixture
    data = load_summary(clip, tmp_path)
    assert data["frames"] == 5
    assert data["players"]["near"]["distance"] == 2.5
    assert data["players"]["far"]["coverage"] == .8
    assert data["ball"]["rays"] == 3


def test_missing_movement(fixture, tmp_path):
    clip, _, _, _ = fixture
    clip.movement = None
    assert load_summary(clip, tmp_path) is None


def test_wrong_checksum(fixture, tmp_path):
    clip, path, _, _ = fixture
    path.write_text("changed")
    with pytest.raises(MovementError, match="checksum"):
        load_summary(clip, tmp_path)


def test_no_other_clip_fallback(fixture, tmp_path):
    clip, _, entry, save = fixture
    entry["clip_id"] = "m1r2"
    save([entry])
    with pytest.raises(MovementError, match="exactly once"):
        load_summary(clip, tmp_path)


def test_duplicate_clip(fixture, tmp_path):
    clip, _, entry, save = fixture
    save([entry, entry])
    with pytest.raises(MovementError, match="exactly once"):
        load_summary(clip, tmp_path)


def test_inconsistent_coverage(fixture, tmp_path):
    clip, _, entry, save = fixture
    entry["summary"]["near"]["coverage"] = 1
    save([entry])
    with pytest.raises(MovementError, match="Inconsistent"):
        load_summary(clip, tmp_path)


def test_missing_file(fixture, tmp_path):
    clip, path, _, _ = fixture
    path.unlink()
    with pytest.raises(MovementError, match="unavailable"):
        load_summary(clip, tmp_path)


def test_wrong_folder(fixture, tmp_path):
    clip, _, entry, save = fixture
    entry["folder"] = "m1r2"
    save([entry])
    with pytest.raises(MovementError, match="folder"):
        load_summary(clip, tmp_path)


def test_app_summary(fixture, tmp_path, no_local_data, monkeypatch):
    from test_selection_ui import entry, run
    clip, _, _, _ = fixture
    raw = entry("m1", 1)
    raw["movement"] = clip.movement
    (no_local_data / "match_registry.json").write_text(json.dumps({"schema_version":1,"clips":{"m1r1":raw}}))
    monkeypatch.setenv("COURTVISION_RESEARCH_ROOT", str(tmp_path))
    at = run("m1r1")
    assert any(m.label == "Active frames" and m.value == "5" for m in at.metric)
    assert sum(m.label == "Observed smoothed path" and m.value == "2.50 m" for m in at.metric) == 2
    at.radio(key="cv_research_analytics").set_value("Data Quality").run()
    assert not at.exception
    assert any(m.label == "Raw ball samples" and m.value == "4 / 5" for m in at.metric)
