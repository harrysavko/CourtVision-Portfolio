"""App tests with Streamlit's AppTest: every page, both datasets, and data fidelity.

Each chart is checked against values read directly from the dataset's files,
so a chart showing the wrong dataset, or a number that is not in the data,
fails the test.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import data_layer as dl  # noqa: E402
from conftest import DASHBOARD_DIR, available_dataset_ids, decode_array, find_chart  # noqa: E402

APP = str(DASHBOARD_DIR / "app.py")
PAGES = ["match-overview", "player-analytics", "shot-analytics", "rally-replay", "data-quality"]
DATASETS = available_dataset_ids()


def run(dataset: str = "synthetic", page: str = "match-overview", query: dict | None = None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    if query is None:
        at.session_state["dataset"] = dataset
        at.session_state["page"] = page
    else:
        for key, value in query.items():
            at.query_params[key] = value
    at.run()
    assert not at.exception, [e.value for e in at.exception]

    sections = {
        "match-overview": "Match Overview",
        "player-analytics": "Player Analytics",
        "shot-analytics": "Shot Analytics",
        "data-quality": "Data Quality",
    }

    if query is None and page in sections:
        selected = sections[page]
        radio = at.radio(key="cv_etl_analytics")
        if radio.value != selected:
            radio.set_value(selected).run()
        assert not at.exception
        assert at.radio(key="cv_etl_analytics").value == selected

    return at


def source(dataset_id: str) -> dict:
    """The dataset's files, read independently of the app."""
    spec = next(s for s in dl.discover_datasets()[0] if s.id == dataset_id)
    folder = spec.data_dir
    return {
        "ball": pd.read_csv(folder / "ball_tracking.csv"),
        "players": pd.read_csv(folder / "player_tracking.csv"),
        "shots": pd.read_csv(folder / "shot_statistics.csv"),
        "summary": pd.read_csv(folder / "player_summary.csv"),
        "quality": json.loads((folder / "data_quality.json").read_text()),
    }


def close(a, b) -> bool:
    a = [None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v) for v in a]
    b = [None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v) for v in b]
    return len(a) == len(b) and all((x is None and y is None) or (x is not None and y is not None and abs(x - y) < 1e-6)
                                    for x, y in zip(a, b))


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(dataset, page):
    at = run(dataset, page)
    assert at.session_state["dataset"] == dataset
    for chart in at.get("plotly_chart"):
        assert chart.proto.alt.strip(), "every chart needs an accessible name"


def test_public_mode_has_only_synthetic_and_ignores_private_links(no_local_data):
    at = run(query={"dataset": "original", "page": "data-quality"})
    assert at.session_state["dataset"] == "synthetic"
    assert at.session_state["page"] == "replay-dashboard"
    assert at.selectbox(key="cv_match").value == "synthetic"
    assert at.selectbox(key="cv_match").options == ["Synthetic demo"]
    assert at.selectbox(key="cv_rally").value == "synthetic"
    assert at.selectbox(key="cv_rally").options == ["Rally 1"]
    assert not any(
        w.label == "Select match footage" for w in at.selectbox
    )
    assert any("only the synthetic demo" in c.value for c in at.caption)
    assert not at.warning


def test_deep_links_select_dataset_and_page():
    if "original" not in DATASETS:
        pytest.skip("private dataset 'original' is not available on this machine")
    at = run(query={"dataset": "original", "page": "shot-analytics"})
    assert at.session_state["dataset"] == "original"
    assert at.session_state["page"] == "shot-analytics"


@pytest.mark.parametrize("dataset", DATASETS)
def test_overview_comparison_uses_selected_dataset(dataset):
    src = source(dataset)
    at = run(dataset, "match-overview")
    chart = find_chart(at, "Player comparison.")
    summary = src["summary"].sort_values("player_id")
    columns = ["distance_m", "average_speed_kmh", "max_speed_kmh", "assigned_shots"]
    for trace, column in zip(chart["data"], columns):
        assert close(decode_array(trace["y"]), summary[column].tolist())
    usable = src["quality"]["usable_detection_rate_pct"]
    assert any(f"{usable:.1f}" in m.value for m in at.markdown), "ball coverage KPI missing or wrong"


@pytest.mark.parametrize("dataset", DATASETS)
def test_shot_charts_use_selected_dataset(dataset):
    src = source(dataset)
    shots = src["shots"].sort_values("shot_id")
    at = run(dataset, "shot-analytics")

    coverage = find_chart(at, "Interval coverage")
    assert close(decode_array(coverage["data"][0]["y"]), (shots["tracking_coverage"] * 100).tolist())

    speed = find_chart(at, "Estimated projected speeds")
    estimates = shots[shots["speed_available"]]
    if estimates.empty:
        assert speed is None, "a speed chart must not appear when no estimates exist"
    else:
        plotted = sorted(float(v) for t in speed["data"] for v in decode_array(t["y"]) if v is not None and not math.isnan(float(v)))
        assert close(plotted, sorted(estimates["estimated_speed_kmh"].tolist()))

    timeline = find_chart(at, "candidate shots from")
    bases = sorted(float(decode_array(t["base"])[0]) for t in timeline["data"])
    assert close(bases, sorted(shots["timestamp"].tolist()))


@pytest.mark.parametrize("dataset", DATASETS)
def test_data_quality_uses_selected_dataset(dataset):
    src = source(dataset)
    q, ball = src["quality"], src["ball"]
    at = run(dataset, "data-quality")

    from conftest import chart_specs
    waterfalls = [
        chart for chart in chart_specs(at)
        if any(
            trace.get("type") == "waterfall"
            for trace in chart["data"]
        )
    ]
    assert len(waterfalls) == 1
    waterfall = waterfalls[0]
    expected = [q["original_ball_detections"], -q["ball_outliers_removed"], q["interpolated_frames"], q["usable_ball_frames"]]
    assert close(decode_array(waterfall["data"][0]["y"]), expected)
    # The quality report itself agrees with the frame-level flags.
    assert expected == [int(ball.detected.sum()), -int(ball.outlier.sum()), int(ball.interpolated.sum()), int(ball.usable.sum())]

    def state(row) -> str:
        if row.outlier and row.interpolated:
            return dl.REJECTED_INTERPOLATED
        if row.outlier:
            return dl.REJECTED
        if row.detected and row.usable:
            return dl.OBSERVED
        if row.interpolated and row.usable:
            return dl.INTERPOLATED
        return dl.MISSING

    counts = ball.apply(state, axis=1).value_counts()
    strip = find_chart(at, "Ball status per frame")
    legend = {t["name"] for t in strip["data"] if t.get("name") and "(" in t["name"]}
    assert legend == {f"{s} ({int(counts.get(s, 0))})" for s in dl.STATUS_ORDER}


@pytest.mark.parametrize("dataset", DATASETS)
def test_replay_shows_selected_dataset_positions(dataset):
    src = source(dataset)
    at = run(dataset, "rally-replay")
    at.radio(key="replay_mode").set_value("Tracking charts").run()
    assert not at.exception, "Tracking charts failed to render"
    frame0 = src["players"][src["players"]["frame"] == 0].sort_values("player_id")
    court = find_chart(at, "player positions on the court")
    assert court is not None, "Court position chart is missing"
    markers = [t for t in court["data"] if t.get("mode") == "markers+text"]
    assert close([float(decode_array(t["x"])[0]) for t in markers], frame0["court_x_m"].tolist())
    image = find_chart(at, "image pixel coordinates")
    assert image is not None, "Image coordinate chart is missing"
    ball0 = src["ball"][src["ball"]["frame"] == 0].iloc[0]
    current = [t for t in image["data"] if str(t.get("name", "")).startswith("Ball (")]
    if ball0["usable"]:
        assert close([float(decode_array(current[0]["x"])[0])], [ball0["ball_x"]])
    else:
        assert not current, "no ball marker may be drawn for a frame without a position"


def test_datasets_do_not_leak_into_each_other():
    if "original" not in DATASETS:
        pytest.skip("private dataset 'original' is not available on this machine")
    ids = {d: source(d)["quality"]["match_id"] for d in ("synthetic", "original")}
    for dataset, other in (("synthetic", "original"), ("original", "synthetic")):
        for page in PAGES:
            at = run(dataset, page)
            text = " ".join(m.value for m in at.sidebar.markdown) + " ".join(m.value for m in at.markdown)
            assert ids[dataset] in text
            assert ids[other] not in text, f"{ids[other]} appeared on {page} for {dataset}"
            specs = json.dumps([json.loads(c.proto.spec) for c in at.get("plotly_chart")])
            assert ids[other] not in specs
