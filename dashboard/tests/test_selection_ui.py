"""Shared selectors and research/ETL isolation through Streamlit AppTest."""
import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def run(dataset="synthetic", page="match-overview"):
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.query_params["dataset"] = dataset
    at.query_params["page"] = page
    at.run()
    assert not at.exception, [e.message for e in at.exception]

    sections = {
        "match-overview": "Match Overview",
        "player-analytics": "Player Analytics",
        "shot-analytics": "Shot Analytics",
        "data-quality": "Data Quality",
    }

    if page in sections:
        keys = [
            widget.key for widget in at.radio
            if widget.key in (
                "cv_research_analytics",
                "cv_etl_analytics",
            )
        ]

        assert len(keys) == 1

        selected = sections[page]
        radio = at.radio(key=keys[0])

        if radio.value != selected:
            radio.set_value(selected).run()

        assert not at.exception
        assert at.radio(key=keys[0]).value == selected

    return at


def entry(match, rally, movement=True):
    return {
        "match_id": match, "match_name": f"Test {match}",
        "tournament": "Test tournament", "rally": rally,
        "players": ["Competitor A", "Competitor B"], "kind": "research",
        "private": True, "identity_verified": False,
        "identity_mapping": {"near": None, "far": None},
        "replay": f"replays/{match}_{rally}.html",
        "movement": f"analytics/{match}_{rally}/movement.json" if movement else None,
    }


def registry(root):
    (root / "match_registry.json").write_text(json.dumps({
        "schema_version": 1,
        "clips": {"m1r1": entry("m1", 1), "m1r2": entry("m1", 2),
                  "m2r1": entry("m2", 1, False)},
    }))


def test_public_selectors(no_local_data):
    at = run("original", "rally-replay")
    assert at.session_state["dataset"] == "synthetic"
    assert at.selectbox(key="cv_match").value == "synthetic"
    assert at.selectbox(key="cv_rally").value == "synthetic"
    assert len(at.selectbox(key="cv_match").options) == 1
    assert not any(w.label == "Select match footage" for w in at.selectbox)
    assert not at.get("video")


def test_research_deep_link_and_navigation(no_local_data):
    registry(no_local_data)
    at = run("m1r2")
    assert at.session_state["dataset"] == "m1r2"
    assert at.selectbox(key="cv_match").value == "m1"
    assert at.selectbox(key="cv_rally").value == "m1r2"
    at.radio(key="cv_research_analytics").set_value("Player Analytics").run()
    assert not at.exception
    assert at.session_state["dataset"] == "m1r2"
    assert not at.get("plotly_chart"), "Research must not show unrelated ETL charts"
    assert any("m1r2" in item.value for item in at.caption)


def test_match_switch_resets_rally(no_local_data):
    registry(no_local_data)
    at = run("m1r2")
    at.selectbox(key="cv_match").set_value("m2").run()
    assert not at.exception
    assert at.session_state["dataset"] == "m2r1"
    assert len(at.selectbox(key="cv_rally").options) == 1
    at.radio(key="cv_research_analytics").set_value("Player Analytics").run()
    assert not at.exception
    assert any("No movement dataset" in item.value for item in at.warning)
    assert not at.get("plotly_chart")


def test_research_rally_switch_and_replay(no_local_data):
    registry(no_local_data)
    at = run("m1r1", "rally-replay")
    assert at.session_state["dataset"] == "m1r1"
    assert not any(w.label == "Select match footage" for w in at.selectbox)
    assert not at.get("video"), "Research replay uses its own iframe"
    at.selectbox(key="cv_rally").set_value("m1r2").run()
    assert not at.exception
    assert at.session_state["dataset"] == "m1r2"
    assert any("m1r2" in item.value for item in at.caption)


def test_switch_from_research_to_synthetic(no_local_data):
    registry(no_local_data)
    at = run("m1r2", "rally-replay")
    at.selectbox(key="cv_match").set_value("synthetic").run()
    assert not at.exception
    assert at.session_state["dataset"] == "synthetic"
    assert not at.get("video")
    assert not any(w.label == "Select match footage" for w in at.selectbox)


def test_invalid_registry_falls_back_with_warning(no_local_data):
    (no_local_data / "match_registry.json").write_text("not json")
    at = run()
    assert at.session_state["dataset"] == "synthetic"
    assert any("Match registry could not be loaded" in item.value for item in at.warning)


def test_project_wide_routes_keep_research_selection(no_local_data):
    import research_page
    registry(no_local_data)
    for page in ("system-architecture", research_page.SLUG):
        at = run("m1r2", page)
        assert at.session_state["dataset"] == "m1r2"
        text = " ".join(m.value for m in at.sidebar.markdown)
        assert "synthetic_match_001" not in text


def test_custom_etl_dataset_remains_selectable(no_local_data):
    from types import SimpleNamespace
    import data_layer as dl
    import selection_ui as su
    custom = SimpleNamespace(id="custom", label="Custom folder", data_dir=no_local_data)
    clips, problems = su.catalog([dl.synthetic_spec(), custom], no_local_data)
    assert not problems
    assert clips["custom"].dataset_id == "custom"
    assert clips["custom"].private
    assert clips["custom"].replay is None
