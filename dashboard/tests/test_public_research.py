
from pathlib import Path

from streamlit.testing.v1 import AppTest

import research_data as rd
from courtvision_start import public_environment


ROOT = Path(__file__).resolve().parents[2]


def test_public_research_bundle(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "COURTVISION_LOCAL_DATA_DIR",
        str(tmp_path / "unapproved")
    )

    monkeypatch.setenv(
        "COURTVISION_RESEARCH_ROOT",
        str(tmp_path / "unapproved-replay")
    )

    monkeypatch.setenv(
        "COURTVISION_DATA_DIR",
        str(tmp_path / "unapproved-custom-data")
    )

    empty = tmp_path / "isolated"
    empty.mkdir()

    env = public_environment(empty, ROOT)

    assert env["COURTVISION_LOCAL_DATA_DIR"] == str(empty / "local")
    assert env["COURTVISION_RESEARCH_ROOT"] == str(empty / "replay")
    assert "COURTVISION_DATA_DIR" not in env

    assert env["COURTVISION_RESEARCH_DIR"] == str(
        ROOT / "research_results"
    )

    for key in (
        "COURTVISION_LOCAL_DATA_DIR",
        "COURTVISION_RESEARCH_ROOT",
        "COURTVISION_RESEARCH_DIR",
    ):
        monkeypatch.setenv(key, env[key])

    monkeypatch.delenv("COURTVISION_DATA_DIR", raising=False)

    data = rd.load_research()

    assert data is not None
    assert not data.problems
    assert all(check.passed for check in data.checks)

    assert data.manifest["in_sample"] is True
    assert len(data.tables) == 6
    assert sum(len(table) for table in data.tables.values()) == 202

    at = AppTest.from_file(
        str(ROOT / "dashboard/app.py"),
        default_timeout=60,
    )

    at.query_params["page"] = "research-system"
    at.run()

    assert not at.exception
    assert at.session_state["page"] == "research-system"
    assert at.selectbox(key="cv_match").value == "synthetic"
    assert len(at.selectbox(key="cv_match").options) == 1
    assert len(at.get("plotly_chart")) > 0
    assert not at.get("video")
