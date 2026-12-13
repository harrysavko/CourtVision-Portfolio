"""CourtVision interactive analytics dashboard.

Run from the repository root:

    streamlit run dashboard/app.py

The synthetic dataset in ``public_expected_output/`` is always available and
is the default. Private real-world datasets imported into the gitignored
``dashboard/local_data/`` folder (see ``import_dataset.py``) appear in the
sidebar's dataset selector on the machine where they were imported. Dataset
files are never modified. All paths are resolved relative to this file, so the
app works locally and on Streamlit Community Cloud.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_layer as dl  # noqa: E402
import research_page  # noqa: E402

# ---------------------------------------------------------------------------
# Regulation court geometry (ITF), meters.
# Matches the coordinate frame used by the ETL homography in src/transform.py:
# x runs across the doubles width (0 -> 10.97), y runs baseline to baseline
# (0 -> 23.77).
# ---------------------------------------------------------------------------

COURT_W = 10.97           # doubles width
COURT_L = 23.77           # baseline to baseline
ALLEY = 1.37              # doubles alley width -> singles width 8.23 m
SERVICE_FROM_NET = 6.40
NET_Y = COURT_L / 2
SERVICE_NEAR = NET_Y - SERVICE_FROM_NET   # 5.485 m from baseline
SERVICE_FAR = NET_Y + SERVICE_FROM_NET
NET_POST_OVERHANG = 0.914
CENTER_MARK = 0.10
BASE_RUNOFF_X = 3.0       # drawn runoff; widened when a dataset's positions go further
BASE_RUNOFF_Y = 4.5
RUNOFF_MARGIN = 0.75

# ---------------------------------------------------------------------------
# Design tokens
# ---------------------------------------------------------------------------

BG = "#0A1224"
SURFACE = "#111C33"
SURFACE_2 = "#16233F"
BORDER = "#22314F"
TEXT = "#E6ECF5"
TEXT_MUTED = "#93A3BD"
GRID = "#1F2C47"
ACCENT = "#C5F04A"        # optic tennis-ball green, UI accent only

# Categorical data colors, validated (CVD + contrast) against SURFACE.
# Players take colors in ID order, so the first player is always green.
PLAYER_PALETTE = ["#78AE22", "#3D8FE6"]
BALL_COLOR = "#D65DB1"
UNASSIGNED_COLOR = "#6B7A93"

STATUS_COLORS = {
    dl.OBSERVED: "#3D8FE6",
    dl.INTERPOLATED: "#C98A12",
    dl.REJECTED_INTERPOLATED: "#D65DB1",
    dl.REJECTED: "#D65DB1",   # drawn as magenta hatching over the missing gray
    dl.MISSING: "#4A5873",
}
NO_POSITION_FILL = {
    dl.MISSING: "rgba(147,163,189,0.14)",
    dl.REJECTED: "rgba(214,93,177,0.16)",
}

COURT_SURFACE = "#1A2A4A"
COURT_RUNOFF = "#131F38"
COURT_LINE = "rgba(236, 242, 250, 0.85)"

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"

# ---------------------------------------------------------------------------
# Page setup and styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="CourtVision · Tennis Analytics",
    page_icon="🎾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"], .stMarkdown, .stText {{
        font-family: {FONT};
    }}
    .stApp {{ background: {BG}; }}
    section[data-testid="stSidebar"] {{
        background: {SURFACE};
        border-right: 1px solid {BORDER};
    }}
    /* CourtVision 18.3.4: compact desktop shell, responsive gutters. */
    .block-container {{ padding-top: 2.3rem; padding-bottom: 2rem; max-width: 1600px;
        padding-left: clamp(1rem, 2.2vw, 2.25rem); padding-right: clamp(1rem, 2.2vw, 2.25rem); }}
    [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] {{ gap: .7rem; }}
    [data-testid="stMainBlockContainer"] h1 {{ font-size: clamp(1.65rem, 2.5vw, 2.25rem); padding: .15rem 0 .4rem; }}
    [data-testid="stMainBlockContainer"] h2 {{ font-size: clamp(1.25rem, 1.8vw, 1.6rem); padding: .2rem 0 .35rem; }}
    [data-testid="stMainBlockContainer"] h3 {{ font-size: clamp(1.05rem, 1.5vw, 1.3rem); padding: .2rem 0; }}
    @media (max-width: 680px) {{ .block-container {{ padding-top: 2.75rem; }} }}
    h1, h2, h3, h4 {{ color: {TEXT}; letter-spacing: -0.01em; }}

    .cv-hero h1 {{ font-size: 2rem; font-weight: 700; margin: 0 0 .15rem 0; }}
    .cv-hero p {{ color: {TEXT_MUTED}; margin: 0; font-size: .95rem; }}
    .cv-eyebrow {{
        color: {ACCENT}; font-size: .72rem; font-weight: 600;
        letter-spacing: .14em; text-transform: uppercase; margin-bottom: .35rem;
    }}

    .cv-banner {{
        display: flex; gap: .75rem; align-items: center;
        background: rgba(197, 240, 74, 0.07);
        border: 1px solid rgba(197, 240, 74, 0.35);
        border-radius: 10px; padding: .6rem .9rem; margin: 1rem 0 1.25rem 0;
        color: {TEXT}; font-size: .86rem;
    }}
    .cv-banner.real {{
        background: rgba(230, 236, 245, 0.05);
        border-color: rgba(230, 236, 245, 0.28);
    }}
    .cv-pill {{
        background: {ACCENT}; color: {BG}; font-weight: 700; font-size: .68rem;
        letter-spacing: .08em; text-transform: uppercase;
        padding: .2rem .55rem; border-radius: 999px; white-space: nowrap;
    }}
    .cv-pill.real {{ background: {TEXT}; color: {BG}; }}

    .cv-kpi-grid {{
        display: grid; gap: .8rem; margin: .25rem 0 1.25rem 0;
        grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
    }}
    .cv-kpi {{
        background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px;
        padding: .9rem 1rem; position: relative; overflow: hidden;
    }}
    .cv-kpi::before {{
        content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px;
        background: {ACCENT}; opacity: .85;
    }}
    .cv-kpi .label {{
        color: {TEXT_MUTED}; font-size: .74rem; font-weight: 500;
        text-transform: uppercase; letter-spacing: .06em;
    }}
    .cv-kpi .value {{
        color: {TEXT}; font-size: 1.6rem; font-weight: 700; line-height: 1.25;
        font-variant-numeric: tabular-nums;
    }}
    .cv-kpi .value.text {{ font-size: 1.15rem; padding-top: .35rem; line-height: 1.3; }}
    .cv-kpi .unit {{ color: {TEXT_MUTED}; font-size: .9rem; font-weight: 500; margin-left: .2rem; }}
    .cv-kpi .note {{ color: {TEXT_MUTED}; font-size: .74rem; margin-top: .15rem; }}

    .cv-card {{
        background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px;
        padding: .9rem 1.1rem; margin-bottom: 1rem; color: {TEXT}; font-size: .88rem;
    }}
    .cv-card.warn {{ border-left: 3px solid #C98A12; }}
    .cv-card.info {{ border-left: 3px solid {ACCENT}; }}
    .cv-card b {{ color: {TEXT}; }}
    .cv-muted {{ color: {TEXT_MUTED}; }}

    .cv-section {{
        color: {TEXT}; font-size: 1.05rem; font-weight: 600;
        margin: 1.2rem 0 .1rem 0;
    }}
    .cv-sub {{ color: {TEXT_MUTED}; font-size: .82rem; margin-bottom: .4rem; }}

    .cv-legend {{ display: flex; flex-wrap: wrap; gap: 1rem; font-size: .82rem; color: {TEXT}; }}
    .cv-swatch {{
        display: inline-block; width: 10px; height: 10px; border-radius: 3px;
        margin-right: .4rem; vertical-align: middle;
    }}
    div[data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 10px; }}
    /* CourtVision 18.3.3: native research metrics share the existing UI palette. */
    [data-testid="stMetric"] {{
        background: {SURFACE}; border: 1px solid {BORDER};
        border-radius: 12px; padding: .6rem .85rem; min-width: 0;
        height: 100%; box-sizing: border-box;
    }}
    [data-testid="stMetricLabel"] {{ color: {TEXT_MUTED}; }}
    [data-testid="stMetricLabel"] p {{ white-space: normal; overflow-wrap: anywhere; font-size: .82rem; }}
    [data-testid="stMetricValue"] {{ color: {TEXT}; font-variant-numeric: tabular-nums; }}
    [data-testid="stMetricValue"] > div {{ font-size: clamp(1.15rem, 2vw, 1.6rem); }}
    [data-testid="stPlotlyChart"] {{
        border: 1px solid {BORDER}; border-radius: 12px;
        background: {SURFACE}; box-sizing: border-box;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Formatting helpers (graceful handling of missing values)
# ---------------------------------------------------------------------------


def is_missing(value) -> bool:
    try:
        return value is None or pd.isna(value)
    except (TypeError, ValueError):
        return False


def fmt(value, decimals: int = 1, suffix: str = "", missing: str = "—") -> str:
    if is_missing(value):
        return missing
    try:
        return f"{float(value):,.{decimals}f}{suffix}"
    except (TypeError, ValueError):
        return str(value)


def fmt_int(value, missing: str = "—") -> str:
    if is_missing(value):
        return missing
    try:
        return f"{int(round(float(value))):,}"
    except (TypeError, ValueError):
        return str(value)


def player_label(pid) -> str:
    if is_missing(pid):
        return "Unassigned"
    return f"Player {int(pid)}"


def player_color(pid) -> str:
    if is_missing(pid):
        return UNASSIGNED_COLOR
    return PLAYER_COLORS.get(int(pid), UNASSIGNED_COLOR)


def kpi_grid(items: list[tuple]) -> None:
    """Render KPI cards. Each item: (label, value, unit, note)."""
    cards = []
    for label, value, unit, note in items:
        unit_html = f'<span class="unit">{unit}</span>' if unit and value != "—" else ""
        note_html = f'<div class="note">{note}</div>' if note else ""
        value_class = "value text" if len(str(value)) > 9 else "value"
        cards.append(
            f'<div class="cv-kpi"><div class="label">{label}</div>'
            f'<div class="{value_class}">{value}{unit_html}</div>{note_html}</div>'
        )
    st.markdown(f'<div class="cv-kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def section(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="cv-section">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="cv-sub">{subtitle}</div>', unsafe_allow_html=True)


def card(html: str, kind: str = "info") -> None:
    st.markdown(f'<div class="cv-card {kind}">{html}</div>', unsafe_allow_html=True)


def show_chart(fig: go.Figure, key: str, alt: str) -> None:
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False}, key=key, alt=alt)


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def status_marker(status: str) -> dict:
    """Bar marker for a ball status; rejected-without-position is hatched."""
    if status == dl.REJECTED:
        return dict(color=STATUS_COLORS[dl.MISSING], line=dict(width=0),
                    pattern=dict(shape="x", fgcolor=STATUS_COLORS[dl.REJECTED], size=5, fillmode="overlay"))
    return dict(color=STATUS_COLORS[status], line=dict(width=0))


# ---------------------------------------------------------------------------
# Dataset selection and loading
# ---------------------------------------------------------------------------

PAGES = ["Replay Dashboard", "Research & System"]
PAGE_SLUGS = {"replay-dashboard": PAGES[0], "research-system": PAGES[1]}
LEGACY_PAGE_SLUGS = {
    **dict.fromkeys(("match-overview", "player-analytics", "shot-analytics",
                     "rally-replay", "data-quality"), "replay-dashboard"),
    "system-architecture": "research-system",
    research_page.SLUG: "research-system",
}

import selection_ui as su

SPECS, DISCOVERY_PROBLEMS = dl.discover_datasets()
SPEC_BY_ID = {spec.id: spec for spec in SPECS}
CLIPS, REGISTRY_PROBLEMS = su.catalog(SPECS, dl.local_data_dir())
DISCOVERY_PROBLEMS.extend(REGISTRY_PROBLEMS)


@st.cache_data(show_spinner=False, max_entries=8)
def load_dataset_cached(dataset_id: str, fingerprint: str, _spec: dl.DatasetSpec) -> dl.Dataset:
    """Load and validate a dataset. ``fingerprint`` changes whenever a file changes."""
    return dl.load_dataset(_spec)


with st.sidebar:
    st.markdown(
        f"""
        <div style="padding:.25rem 0 1rem 0;">
          <div style="font-size:1.35rem;font-weight:700;color:{TEXT};">🎾 CourtVision</div>
          <div style="color:{TEXT_MUTED};font-size:.8rem;">Tennis tracking &amp; performance analytics</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    SELECTED_CLIP = su.choose_clip(CLIPS)
    if len(CLIPS) == 1 and SELECTED_CLIP.kind == "synthetic":
        st.caption("Real-world datasets are private and stay on the machine they were imported on. "
                   "This deployment includes only the synthetic demo.")

    if st.session_state.get("page") not in PAGE_SLUGS:
        requested = str(st.query_params.get("page", "")).lower()
        requested = LEGACY_PAGE_SLUGS.get(requested, requested)
        st.session_state["page"] = requested if requested in PAGE_SLUGS else next(iter(PAGE_SLUGS))

    page_slug = st.radio(
        "Navigate", list(PAGE_SLUGS), format_func=PAGE_SLUGS.get,
        key="page", label_visibility="collapsed",
    )
    if st.query_params.get("page") != page_slug:
        st.query_params["page"] = page_slug

page = PAGE_SLUGS.get(page_slug, PAGES[0])
IS_RESEARCH_CLIP = SELECTED_CLIP.kind == "research"
IS_PROJECT_WIDE = page == "Research & System"

# Research rallies never enter the ETL analytics pages. The project-wide
# pages retain the existing UI helpers but do not display synthetic facts.
if IS_RESEARCH_CLIP and not IS_PROJECT_WIDE:
    for problem in DISCOVERY_PROBLEMS:
        st.warning(problem)
    su.render_research_clip(SELECTED_CLIP, page)
    st.stop()

selected_id = SELECTED_CLIP.dataset_id
SPEC = SPEC_BY_ID[selected_id] if selected_id is not None else SPEC_BY_ID["synthetic"]
DATA = load_dataset_cached(SPEC.id, dl.fingerprint(SPEC), SPEC)

BALL: pd.DataFrame | None = DATA.ball
PLAYERS: pd.DataFrame | None = DATA.players
SHOTS: pd.DataFrame | None = DATA.shots
SUMMARY: pd.DataFrame | None = DATA.summary
QUALITY: dict = DATA.quality
CALIBRATION: dict | None = DATA.calibration
ETL: dict = DATA.etl_parameters or {}
IS_SYNTHETIC = SPEC.is_synthetic
IS_REAL = SPEC.kind == "real"
PROBLEMS = [*DISCOVERY_PROBLEMS, *DATA.problems]


def q(key: str, fallback=None):
    """Read a data_quality.json value, falling back to a value derived from the CSVs."""
    value = QUALITY.get(key)
    return fallback if is_missing(value) else value


def first_value(df: pd.DataFrame | None, col: str):
    if df is None or col not in df.columns or df[col].dropna().empty:
        return None
    return df[col].dropna().iloc[0]


def infer_fps() -> float | None:
    for value in (QUALITY.get("fps"), (SPEC.manifest.get("video") or {}).get("fps")):
        if isinstance(value, (int, float)) and not is_missing(value) and value > 0:
            return float(value)
    if BALL is not None and BALL["timestamp"].notna().sum() > 1:
        step = BALL["timestamp"].diff().median()
        if not is_missing(step) and step > 0:
            return float(1 / step)
    return None


MATCH_ID = q("match_id") or first_value(BALL, "match_id") or first_value(PLAYERS, "match_id") or "unknown"
_fps = infer_fps()
if _fps is None:
    PROBLEMS.append("The frame rate is unknown, so times are shown in frames.")
FPS = _fps or 1.0
PLAYER_IDS = (
    sorted(int(p) for p in PLAYERS["player_id"].dropna().unique())
    if PLAYERS is not None else []
)
PLAYER_COLORS = {
    pid: PLAYER_PALETTE[i] if i < len(PLAYER_PALETTE) else UNASSIGNED_COLOR
    for i, pid in enumerate(PLAYER_IDS)
}
TOTAL_FRAMES = q(
    "total_frames",
    int(BALL["frame"].nunique()) if BALL is not None
    else int(PLAYERS["frame"].nunique()) if PLAYERS is not None else None,
)
DURATION_S = q("duration_seconds", (TOTAL_FRAMES / FPS) if TOTAL_FRAMES and FPS else None)


def _image_extent(columns: list[tuple[pd.DataFrame | None, str]], base: int | None) -> int:
    """Frame size for the image panel: the dataset's frame size, widened if the data exceed it."""
    extent = float(base or 0)
    for df, col in columns:
        if df is not None and col in df.columns and df[col].notna().any():
            extent = max(extent, float(df[col].max()))
    return int(np.ceil(extent)) if extent > 0 else 1


IMAGE_W = _image_extent([(BALL, "ball_x"), (PLAYERS, "pixel_x")], DATA.image_size[0] if DATA.image_size else None)
IMAGE_H = _image_extent([(BALL, "ball_y"), (PLAYERS, "pixel_y")], DATA.image_size[1] if DATA.image_size else None)


def _court_runoff() -> tuple[float, float]:
    """Runoff drawn around the court, widened so every position stays on screen."""
    rx, ry = BASE_RUNOFF_X, BASE_RUNOFF_Y
    if PLAYERS is not None:
        xs = pd.concat([PLAYERS[c] for c in ("court_x_m", "raw_court_x_m") if c in PLAYERS]).dropna()
        ys = pd.concat([PLAYERS[c] for c in ("court_y_m", "raw_court_y_m") if c in PLAYERS]).dropna()
        if not xs.empty:
            rx = max(rx, -xs.min() + RUNOFF_MARGIN, xs.max() - COURT_W + RUNOFF_MARGIN)
        if not ys.empty:
            ry = max(ry, -ys.min() + RUNOFF_MARGIN, ys.max() - COURT_L + RUNOFF_MARGIN)
    return float(rx), float(ry)


RUNOFF_X, RUNOFF_Y = _court_runoff()


def player_side(pid) -> str | None:
    """Which half of the court a player mostly occupies, relative to the camera."""
    if PLAYERS is None:
        return None
    ys = PLAYERS.loc[PLAYERS["player_id"] == pid, "court_y_m"].dropna()
    if ys.empty:
        return None
    return "far side" if ys.mean() < NET_Y else "near side"


def ball_usable_at(frame) -> bool | None:
    if BALL is None or is_missing(frame):
        return None
    row = BALL[BALL["frame"] == int(frame)]
    return None if row.empty else bool(row.iloc[0]["usable"])


def no_position_runs() -> list[tuple[int, int, str]]:
    """Runs of frames without a ball position, tagged with their status."""
    if BALL is None:
        return []
    out = []
    for status in (dl.MISSING, dl.REJECTED):
        out += [(a, b, status) for a, b in dl.runs(BALL["status"] == status, BALL["frame"])]
    return sorted(out)


def status_counts() -> pd.Series:
    if BALL is None:
        return pd.Series(0, index=dl.STATUS_ORDER)
    return BALL["status"].value_counts().reindex(dl.STATUS_ORDER, fill_value=0)


# ETL thresholds are quoted only when the producing ETL version is known.
MIN_COVERAGE = ETL.get("shot_min_coverage")
MAX_GAP = ETL.get("interpolation_max_gap_frames")
MAX_JUMP = ETL.get("outlier_max_jump_px")
SMOOTHING = ETL.get("smoothing_window_frames")
ATTRIBUTION = ETL.get("attribution_max_box_heights")

# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------


def base_layout(fig: go.Figure, height: int = 380, **kwargs) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=TEXT, size=12),
        margin=dict(l=48, r=20, t=48, b=44),
        hoverlabel=dict(bgcolor=SURFACE_2, bordercolor=BORDER, font=dict(family=FONT, color=TEXT)),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
            bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT),
        ),
        title=dict(font=dict(size=14, color=TEXT), x=0.01, xanchor="left"),
        **kwargs,
    )
    fig.update_xaxes(
        gridcolor=GRID, zerolinecolor=GRID, linecolor=BORDER,
        tickfont=dict(color=TEXT_MUTED), title_font=dict(color=TEXT_MUTED),
    )
    fig.update_yaxes(
        gridcolor=GRID, zerolinecolor=GRID, linecolor=BORDER,
        tickfont=dict(color=TEXT_MUTED), title_font=dict(color=TEXT_MUTED),
    )
    return fig


def court_shapes(xref: str = "x", yref: str = "y") -> list[dict]:
    """Regulation tennis court lines in meters."""
    line = dict(color=COURT_LINE, width=2)
    shapes = [
        # Runoff and playing surface
        dict(type="rect", x0=-RUNOFF_X, x1=COURT_W + RUNOFF_X, y0=-RUNOFF_Y, y1=COURT_L + RUNOFF_Y,
             fillcolor=COURT_RUNOFF, line=dict(width=0), layer="below"),
        dict(type="rect", x0=0, x1=COURT_W, y0=0, y1=COURT_L,
             fillcolor=COURT_SURFACE, line=line, layer="below"),
        # Singles sidelines
        dict(type="line", x0=ALLEY, x1=ALLEY, y0=0, y1=COURT_L, line=line, layer="below"),
        dict(type="line", x0=COURT_W - ALLEY, x1=COURT_W - ALLEY, y0=0, y1=COURT_L, line=line, layer="below"),
        # Service lines
        dict(type="line", x0=ALLEY, x1=COURT_W - ALLEY, y0=SERVICE_NEAR, y1=SERVICE_NEAR, line=line, layer="below"),
        dict(type="line", x0=ALLEY, x1=COURT_W - ALLEY, y0=SERVICE_FAR, y1=SERVICE_FAR, line=line, layer="below"),
        # Center service line
        dict(type="line", x0=COURT_W / 2, x1=COURT_W / 2, y0=SERVICE_NEAR, y1=SERVICE_FAR, line=line, layer="below"),
        # Center marks
        dict(type="line", x0=COURT_W / 2, x1=COURT_W / 2, y0=0, y1=CENTER_MARK * 2, line=line, layer="below"),
        dict(type="line", x0=COURT_W / 2, x1=COURT_W / 2, y0=COURT_L - CENTER_MARK * 2, y1=COURT_L, line=line, layer="below"),
        # Net (extends past the doubles sidelines to the posts)
        dict(type="line", x0=-NET_POST_OVERHANG, x1=COURT_W + NET_POST_OVERHANG, y0=NET_Y, y1=NET_Y,
             line=dict(color="rgba(236,242,250,0.95)", width=3, dash="dot"), layer="below"),
    ]
    for s in shapes:
        s["xref"], s["yref"] = xref, yref
    return shapes


def court_figure(height: int = 620, title: str = "") -> go.Figure:
    fig = go.Figure()
    base_layout(fig, height=height)
    fig.update_layout(
        shapes=court_shapes(),
        plot_bgcolor=SURFACE,
        margin=dict(l=10, r=10, t=56 if title else 30, b=10),
        title=dict(text=title),
    )
    fig.update_xaxes(
        range=[-RUNOFF_X, COURT_W + RUNOFF_X], showgrid=False, zeroline=False,
        showticklabels=False, showline=False, ticks="", constrain="domain", fixedrange=True,
    )
    # y reversed so the far baseline (y = 0) appears at the top, matching the camera view.
    fig.update_yaxes(
        range=[COURT_L + RUNOFF_Y, -RUNOFF_Y], showgrid=False, zeroline=False,
        showticklabels=False, showline=False, ticks="", scaleanchor="x", scaleratio=1,
        constrain="domain", fixedrange=True,
    )
    fig.add_annotation(
        x=COURT_W + NET_POST_OVERHANG + 0.2, y=NET_Y, text="NET", showarrow=False,
        font=dict(size=10, color=TEXT_MUTED), xanchor="left",
    )
    fig.add_annotation(
        x=COURT_W / 2, y=COURT_L + RUNOFF_Y - 0.6,
        text="Court coordinates (m) · regulation 23.77 × 10.97", showarrow=False,
        font=dict(size=10, color=TEXT_MUTED),
    )
    return fig


def image_figure(height: int = 460, title: str = "") -> go.Figure:
    """Axes in image pixel coordinates (origin top-left, y downwards)."""
    fig = go.Figure()
    base_layout(fig, height=height)
    fig.update_layout(title=dict(text=title), margin=dict(l=56, r=16, t=56 if title else 30, b=44))
    fig.update_xaxes(range=[0, IMAGE_W], title="image x (px)", constrain="domain")
    fig.update_yaxes(range=[IMAGE_H, 0], title="image y (px)", scaleanchor="x", scaleratio=1)
    fig.add_shape(
        type="rect", x0=0, y0=0, x1=IMAGE_W, y1=IMAGE_H,
        line=dict(color=BORDER, width=1), fillcolor="rgba(0,0,0,0)", layer="below",
    )
    # Court outline from the dataset's own calibration keypoints (pixel space), if available.
    if CALIBRATION and len(CALIBRATION.get("court_keypoints", [])) >= 8:
        kp = CALIBRATION["court_keypoints"]
        pts = [(kp[i], kp[i + 1]) for i in range(0, len(kp) - 1, 2)]
        outline = [pts[0], pts[1], pts[3], pts[2], pts[0]]
        fig.add_trace(go.Scatter(
            x=[p[0] for p in outline], y=[p[1] for p in outline], mode="lines",
            line=dict(color="rgba(236,242,250,0.35)", width=1.5),
            name="Court outline", hoverinfo="skip",
        ))
    return fig


def empty_note(message: str) -> None:
    card(f'<span class="cv-muted">{message}</span>', kind="warn")


# ---------------------------------------------------------------------------
# Sidebar: dataset facts and provenance
# ---------------------------------------------------------------------------

if not IS_RESEARCH_CLIP:
    with st.sidebar:
        st.markdown("---")
        resolution = f"{DATA.image_size[0]} × {DATA.image_size[1]} px" if DATA.image_size else "unknown"
        st.markdown(
            f"""
            <div style="font-size:.78rem;color:{TEXT_MUTED};line-height:1.6;">
              <div><b style="color:{TEXT};">Match</b> · {MATCH_ID}</div>
              <div><b style="color:{TEXT};">Frames</b> · {fmt_int(TOTAL_FRAMES)} @ {fmt(_fps, 0)} FPS</div>
              <div><b style="color:{TEXT};">Frame size</b> · {resolution}</div>
              <div><b style="color:{TEXT};">Source</b> · {SPEC.data_dir.name}/</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if IS_SYNTHETIC:
            st.markdown(
                '<div class="cv-banner" style="margin-top:1rem;flex-direction:column;align-items:flex-start;gap:.4rem;">'
                '<span class="cv-pill">Synthetic demo data</span>'
                '<span style="font-size:.78rem;">Simulated rally from the public sample generator. '
                'Not real match results.</span></div>',
                unsafe_allow_html=True,
            )
        elif IS_REAL:
            st.markdown(
                '<div class="cv-banner real" style="margin-top:1rem;flex-direction:column;align-items:flex-start;gap:.4rem;">'
                '<span class="cv-pill real">Real data · local only</span>'
                '<span style="font-size:.78rem;">Private broadcast-derived tracking. '
                'Not part of the public repository or deployment.</span></div>',
                unsafe_allow_html=True,
            )
        with st.expander("Dataset details"):
            if SPEC.manifest.get("description"):
                st.caption(SPEC.manifest["description"])
            for check in DATA.checks:
                icon = ":material/check_circle:" if check.passed else ":material/error:"
                st.markdown(f"{icon} **{check.name}** · {check.detail}")
            if SPEC.manifest.get("privacy"):
                st.caption(SPEC.manifest["privacy"])
            notes = SPEC.manifest.get("notes") or []
            if notes:
                st.markdown("\n".join(f"- {note}" for note in notes))

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

IS_RESEARCH_PAGE = IS_PROJECT_WIDE
subtitle = (
    "Detector evaluation, generalization and reconstruction results from the CourtVision research program."
    if IS_RESEARCH_PAGE else
    "Player movement, ball tracking and candidate shot analytics from the CourtVision ETL pipeline."
)
st.markdown(
    f"""
    <div class="cv-hero">
      <div class="cv-eyebrow">CourtVision · {page}</div>
      <h1>{page}</h1>
      <p>{subtitle}</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def banner(pill: str, text: str) -> None:
    st.markdown(f'<div class="cv-banner real"><span class="cv-pill real">{pill}</span><span>{text}</span></div>',
                unsafe_allow_html=True)


if IS_RESEARCH_PAGE or (IS_RESEARCH_CLIP and IS_PROJECT_WIDE):
    pass  # project-wide pages do not describe the selected ETL dataset
elif IS_SYNTHETIC:
    st.markdown(
        '<div class="cv-banner"><span class="cv-pill">Synthetic demo data</span>'
        "<span>This dataset is simulated. The figures show how the ETL pipeline behaves. "
        "They are not real match results or measures of computer vision model accuracy.</span></div>",
        unsafe_allow_html=True,
    )
elif IS_REAL:
    st.markdown(
        '<div class="cv-banner real"><span class="cv-pill real">Real data · local only</span>'
        "<span>Tracking from a professional broadcast rally, processed by the original ETL. "
        "Ball and player positions are computer-vision detections and ETL estimates, not ground truth, "
        "and coverage figures are not accuracy figures. This private dataset is never part of the public deployment.</span></div>",
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="cv-banner real"><span class="cv-pill real">Custom data</span>'
        f"<span>ETL output loaded from <code>{SPEC.data_dir}</code>. Its provenance has not been recorded.</span></div>",
        unsafe_allow_html=True,
    )

if not IS_RESEARCH_PAGE and not IS_RESEARCH_CLIP:
    for problem in PROBLEMS:
        st.warning(problem)
else:
    for problem in REGISTRY_PROBLEMS:
        st.warning(problem)


# ---------------------------------------------------------------------------
# Page 1 — Match Overview
# ---------------------------------------------------------------------------



def show_pipeline_architecture() -> None:
    from pathlib import Path

    with st.expander(
        "System Architecture & Data Pipeline",
        expanded=True
    ):
        st.markdown(
            "CourtVision combines computer vision, "
            "containerized data engineering, and interactive "
            "tennis performance analytics."
        )

        diagram = (
            Path(__file__).resolve().parents[1]
            / "assets" / "courtvision-architecture.svg"
        )

        if diagram.exists():
            st.image(str(diagram))
        else:
            st.warning("Architecture diagram not found.")

        st.markdown("""
**Computer Vision** — Detect players, track the
ball, and calibrate court coordinates from footage.

**ETL Pipeline** — Extract tracking records,
validate detections, remove outliers, interpolate
missing positions, and calculate movement statistics.

**Storage** — Persist processed tracking data,
shot statistics, player summaries, and quality metrics.

**Analytics** — Visualize processed results through
the CourtVision dashboard.

**Research Replay** — Display synchronized footage
and experimental tracking overlays using the separate
browser-based renderer.
        """)

        st.caption(
            "The diagram shows the reproducible submitted "
            "ETL pipeline. Computer vision research and newer "
            "video replays extend this architecture."
        )


def page_overview() -> None:

    usable_rate = q("usable_detection_rate_pct", BALL["usable"].mean() * 100 if BALL is not None else None)
    original_rate = q("original_detection_rate_pct", BALL["detected"].mean() * 100 if BALL is not None else None)
    player_rate = q("player_detection_rate_pct", PLAYERS["detected"].mean() * 100 if PLAYERS is not None else None)
    shots = q("candidate_shots", len(SHOTS) if SHOTS is not None else None)
    assigned = q("assigned_shots", int(SHOTS["player_id"].notna().sum()) if SHOTS is not None else None)

    kpi_grid([
        ("Rally duration", fmt(DURATION_S, 2), "s", f"{fmt_int(TOTAL_FRAMES)} frames at {fmt(_fps, 0)} FPS"),
        ("Candidate shots", fmt_int(shots), "", f"{fmt_int(assigned)} attributed to a player"),
        ("Ball coverage", fmt(usable_rate, 1), "%", f"after processing · {fmt(original_rate, 1)}% raw detections"),
        ("Player coverage", fmt(player_rate, 1), "%", "player-frame records with a detection"),
    ])

    if SUMMARY is None or SUMMARY.empty:
        empty_note("Player summary data is unavailable.")
        return

    section("Player comparison", "Movement totals from player_summary.csv. Each metric has its own panel and scale.")
    summary = SUMMARY.sort_values("player_id")

    cols = st.columns(len(summary))
    for col, (_, row) in zip(cols, summary.iterrows()):
        pid = row["player_id"]
        side = player_side(pid)
        side_html = f'<span class="cv-muted" style="font-weight:400;font-size:.8rem;"> · {side} of the court</span>' if side else ""
        with col:
            st.markdown(
                f'<div class="cv-card" style="border-left:3px solid {player_color(pid)};">'
                f'<div style="font-weight:600;font-size:1rem;margin-bottom:.4rem;">{player_label(pid)}{side_html}</div>'
                f'<div class="cv-muted" style="display:grid;grid-template-columns:1fr auto;gap:.2rem 1rem;">'
                f'<span>Distance traveled</span><b>{fmt(row.get("distance_m"), 2, " m")}</b>'
                f'<span>Average speed</span><b>{fmt(row.get("average_speed_kmh"), 2, " km/h")}</b>'
                f'<span>Max speed</span><b>{fmt(row.get("max_speed_kmh"), 2, " km/h")}</b>'
                f'<span>Tracking coverage</span><b>{fmt(row.get("detection_rate_pct"), 1, "%")}</b>'
                f'<span>Candidate shots attributed</span><b>{fmt_int(row.get("assigned_shots"))}</b>'
                f"</div></div>",
                unsafe_allow_html=True,
            )

    metrics = [
        ("distance_m", "Distance traveled", "m"),
        ("average_speed_kmh", "Average speed", "km/h"),
        ("max_speed_kmh", "Max speed", "km/h"),
        ("assigned_shots", "Shots attributed", "shots"),
    ]
    fig = make_subplots(rows=1, cols=len(metrics), subplot_titles=[f"{m[1]} ({m[2]})" for m in metrics],
                        horizontal_spacing=0.07)
    labels = [player_label(p) for p in summary["player_id"]]
    colors = [player_color(p) for p in summary["player_id"]]
    for i, (col, name, unit) in enumerate(metrics, start=1):
        values = summary[col] if col in summary.columns else pd.Series([np.nan] * len(summary))
        fig.add_trace(go.Bar(
            x=labels, y=values, marker=dict(color=colors, cornerradius=4),
            text=[fmt(v, 0 if col == "assigned_shots" else 2) for v in values],
            textposition="outside", textfont=dict(color=TEXT, size=11), cliponaxis=False,
            hovertemplate="%{x}<br>" + name + ": %{y:.2f} " + unit + "<extra></extra>",
            showlegend=False,
        ), row=1, col=i)
        top = np.nanmax(values.to_numpy(dtype=float)) if values.notna().any() else 1
        fig.update_yaxes(range=[0, (top or 1) * 1.25], row=1, col=i)
    base_layout(fig, height=330)
    fig.update_layout(bargap=0.45, margin=dict(t=56))
    fig.update_annotations(font=dict(size=12, color=TEXT_MUTED))
    compare_alt = "; ".join(
        f"{player_label(r['player_id'])}: {fmt(r.get('distance_m'), 1)} m, "
        f"{fmt(r.get('average_speed_kmh'), 1)} km/h average, {fmt(r.get('max_speed_kmh'), 1)} km/h max, "
        f"{fmt_int(r.get('assigned_shots'))} shots"
        for _, r in summary.iterrows()
    )
    show_chart(fig, key="overview_compare", alt=f"Player comparison. {compare_alt}.")

    left, right = st.columns([1.15, 1])
    with left:
        section("Tracking coverage", "Share of frames with a usable position")
        cov_labels, cov_values, cov_notes, cov_colors = [], [], [], []
        if original_rate is not None:
            cov_labels.append("Ball · raw detections")
            cov_colors.append(BALL_COLOR)
            cov_values.append(original_rate)
            cov_notes.append(f"{fmt_int(q('original_ball_detections'))} of {fmt_int(TOTAL_FRAMES)} frames")
        if usable_rate is not None:
            cov_labels.append("Ball · after processing")
            cov_colors.append(BALL_COLOR)
            cov_values.append(usable_rate)
            cov_notes.append(f"{fmt_int(q('usable_ball_frames'))} of {fmt_int(TOTAL_FRAMES)} frames")
        for _, row in summary.iterrows():
            cov_labels.append(player_label(row["player_id"]))
            cov_colors.append(player_color(row["player_id"]))
            cov_values.append(row.get("detection_rate_pct"))
            cov_notes.append(f"{fmt_int(row.get('detected_frames'))} of {fmt_int(row.get('total_frames'))} frames")
        fig = go.Figure(go.Bar(
            y=cov_labels, x=cov_values, orientation="h",
            marker=dict(color=cov_colors, cornerradius=4),
            text=[fmt(v, 1, "%") for v in cov_values], textposition="outside",
            textfont=dict(color=TEXT), cliponaxis=False, customdata=cov_notes,
            hovertemplate="%{y}<br>%{x:.2f}% · %{customdata}<extra></extra>",
        ))
        base_layout(fig, height=280)
        fig.update_layout(margin=dict(l=10, r=50, t=20, b=36), bargap=0.4)
        fig.update_xaxes(range=[0, 108], ticksuffix="%")
        fig.update_yaxes(autorange="reversed", showgrid=False)
        show_chart(fig, key="overview_coverage", alt=(
            f"Ball positions available in {fmt(original_rate, 1)}% of frames from raw detections and "
            f"{fmt(usable_rate, 1)}% after processing; players detected in {fmt(player_rate, 1)}% of records."
        ))
    with right:
        section("How to read these figures")
        card(
            "<b>Distance and speed</b> come from smoothed court positions. Those positions are "
            "projected from image coordinates through the court homography, so they are approximate.<br><br>"
            "<b>Coverage</b> measures how complete the ETL output is. It does not measure how accurate "
            "the positions are, and interpolated ball positions are estimates rather than observations.<br><br>"
            "<b>Candidate shots</b> are event frames supplied to the pipeline. No one has verified them independently.",
            kind="info",
        )

    with st.expander("Player summary table"):
        st.dataframe(summary, width="stretch", hide_index=True,
                     alt=f"Player summary for {', '.join(labels)} from player_summary.csv.")


# ---------------------------------------------------------------------------
# Page 2 — Player Analytics
# ---------------------------------------------------------------------------


def page_players() -> None:
    if PLAYERS is None or PLAYERS.empty:
        empty_note("Player tracking data is unavailable.")
        return

    smoothing_text = f"the ETL's {SMOOTHING}-frame rolling average" if SMOOTHING else "the ETL's rolling average"
    c1, c2, c3, c4 = st.columns([1.3, 1.25, 1, 0.85])
    with c1:
        chosen = st.multiselect(
            "Players", PLAYER_IDS, default=PLAYER_IDS, format_func=player_label,
        )
    with c2:
        positions = st.radio(
            "Positions", ["Smoothed", "Raw (pre-smoothing)"], horizontal=True,
            help=f"Smoothed positions use {smoothing_text}. Raw positions are the direct homography projections.",
        )
    with c3:
        bin_size = st.select_slider("Heatmap cell size (m)", options=[0.25, 0.5, 0.75, 1.0], value=0.5)
    with c4:
        zoom = st.toggle("Zoom to half court", value=False, help="Crop each heatmap to the player's own half of the court.")

    if not chosen:
        st.info("Select at least one player.")
        return

    xcol, ycol = ("court_x_m", "court_y_m") if positions == "Smoothed" else ("raw_court_x_m", "raw_court_y_m")
    df = PLAYERS[PLAYERS["player_id"].isin(chosen)].dropna(subset=[xcol, ycol])

    section("Positioning heatmaps", "Time spent per court cell, one panel per player, drawn to regulation dimensions")
    heat_cols = st.columns(len(chosen))
    for col, pid in zip(heat_cols, chosen):
        pdf = df[df["player_id"] == pid]
        fig = court_figure(height=600, title=f"{player_label(pid)} · positioning density")
        if pdf.empty:
            fig.add_annotation(x=COURT_W / 2, y=NET_Y, text="No positions", showarrow=False)
            heat_alt = f"No positions for {player_label(pid)}."
        else:
            color = player_color(pid)
            frame_dt = 1 / FPS if FPS else 1
            fig.add_trace(go.Histogram2d(
                x=pdf[xcol], y=pdf[ycol],
                xbins=dict(start=-RUNOFF_X, end=COURT_W + RUNOFF_X, size=bin_size),
                ybins=dict(start=-RUNOFF_Y, end=COURT_L + RUNOFF_Y, size=bin_size),
                z=np.full(len(pdf), frame_dt), histfunc="sum",
                colorscale=[[0, "rgba(0,0,0,0)"], [0.001, hex_to_rgba(color, 0.25)], [1, color]],
                zmin=0, showscale=True,
                colorbar=dict(title=dict(text="seconds", font=dict(color=TEXT_MUTED, size=11)),
                              tickfont=dict(color=TEXT_MUTED, size=10), thickness=10, len=0.5,
                              outlinewidth=0),
                hovertemplate="x %{x} m<br>y %{y} m<br>%{z:.2f} s<extra></extra>",
                name=player_label(pid),
            ))
            heat_alt = (
                f"{player_label(pid)} stays on the {player_side(pid) or 'court'}, centred near "
                f"x {pdf[xcol].mean():.1f} m and y {pdf[ycol].mean():.1f} m."
            )
        if zoom and not pdf.empty:
            fig.update_xaxes(range=[-1.5, COURT_W + 1.5])
            if pdf[ycol].mean() < NET_Y:
                fig.update_yaxes(range=[NET_Y + 1.0, -RUNOFF_Y])
            else:
                fig.update_yaxes(range=[COURT_L + RUNOFF_Y, NET_Y - 1.0])
        with col:
            show_chart(fig, key=f"heat_{pid}", alt=heat_alt)

    left, right = st.columns([1, 1.25])
    with left:
        section("Movement trails", "Full rally path. The circle marks the start and the square marks the end.")
        fig = court_figure(height=640)
        for pid in chosen:
            pdf = df[df["player_id"] == pid].sort_values("frame")
            if pdf.empty:
                continue
            color = player_color(pid)
            fig.add_trace(go.Scatter(
                x=pdf[xcol], y=pdf[ycol], mode="lines", line=dict(color=color, width=2),
                name=player_label(pid), customdata=np.stack([pdf["frame"], pdf["timestamp"]], axis=-1),
                hovertemplate=player_label(pid) + "<br>frame %{customdata[0]} · %{customdata[1]:.2f} s"
                              "<br>x %{x:.2f} m · y %{y:.2f} m<extra></extra>",
            ))
            for idx, symbol in ((0, "circle"), (-1, "square")):
                fig.add_trace(go.Scatter(
                    x=[pdf[xcol].iloc[idx]], y=[pdf[ycol].iloc[idx]], mode="markers",
                    marker=dict(color=color, size=10, symbol=symbol, line=dict(color=SURFACE, width=2)),
                    showlegend=False, hoverinfo="skip",
                ))
        trails_alt = "; ".join(f"{player_label(p)} on the {player_side(p) or 'court'}" for p in chosen)
        show_chart(fig, key="trails", alt=f"Movement paths over the rally: {trails_alt}.")
    with right:
        section("Speed over time", "Instantaneous speed between consecutive frames (km/h)")
        fig = go.Figure()
        peaks = []
        for pid in chosen:
            pdf = PLAYERS[PLAYERS["player_id"] == pid].sort_values("timestamp")
            fig.add_trace(go.Scatter(
                x=pdf["timestamp"], y=pdf["speed_kmh"], mode="lines", connectgaps=False,
                line=dict(color=player_color(pid), width=2), name=player_label(pid),
                hovertemplate="%{y:.2f} km/h<extra>" + player_label(pid) + "</extra>",
            ))
            peaks.append(f"{player_label(pid)} peaks at {fmt(pdf['speed_kmh'].max(), 1)} km/h")
        n_shots = 0
        if SHOTS is not None:
            for _, s in SHOTS.iterrows():
                if not is_missing(s["timestamp"]):
                    n_shots += 1
                    fig.add_vline(x=s["timestamp"], line=dict(color=BORDER, width=1, dash="dot"))
                    fig.add_annotation(x=s["timestamp"], y=1.0, yref="paper", text=f"S{int(s['shot_id'])}",
                                       showarrow=False, font=dict(size=10, color=TEXT_MUTED), yanchor="bottom")
        base_layout(fig, height=350, hovermode="x unified")
        fig.update_layout(margin=dict(t=80), legend=dict(y=1.13))
        fig.update_xaxes(title="time (s)")
        fig.update_yaxes(title="speed (km/h)", rangemode="tozero")
        show_chart(fig, key="speed_time", alt=f"Player speed over the rally. {'; '.join(peaks)}.")
        shot_range = f" (S1–S{n_shots})" if n_shots > 1 else ""
        st.caption(f"Dotted lines mark candidate shot frames{shot_range}. The first frame of each player has no speed, because speed needs a previous position.")

        section("Comparison metrics", "Calculated from player_tracking.csv for the current position mode")
        table = {}
        for pid in chosen:
            pdf = df[df["player_id"] == pid].sort_values("frame")
            if pdf.empty:
                continue
            step = np.hypot(pdf[xcol].diff(), pdf[ycol].diff())
            spd = pdf["speed_kmh"]
            depth = pdf[ycol] if pdf[ycol].mean() < NET_Y else COURT_L - pdf[ycol]
            table[player_label(pid)] = {
                "Distance traveled (m)": fmt(step.sum(min_count=1), 2),
                "Mean speed (km/h)": fmt(spd.mean(), 2),
                "90th percentile speed (km/h)": fmt(spd.quantile(0.9) if spd.notna().any() else None, 2),
                "Max speed (km/h)": fmt(spd.max(), 2),
                "Lateral range (m)": fmt(pdf[xcol].max() - pdf[xcol].min(), 2),
                "Depth range (m)": fmt(pdf[ycol].max() - pdf[ycol].min(), 2),
                "Mean distance from own baseline (m)": fmt(depth.mean(), 2),
                "Frames": fmt_int(len(pdf)),
            }
        st.dataframe(pd.DataFrame(table).rename_axis("Metric").reset_index(), width="stretch", hide_index=True,
                     alt="Movement metrics per selected player, computed from player_tracking.csv.")
        st.caption(
            "Speeds always come from the ETL's smoothed-position speed_kmh column. "
            "The distance shown here is recomputed from the positions you selected, so in raw mode it can differ from the summary table. "
            "A negative mean distance from the baseline means the player stood behind it."
        )


# ---------------------------------------------------------------------------
# Page 3 — Shot Analytics
# ---------------------------------------------------------------------------


def estimate_reason(s) -> str | None:
    """Why the ETL produced no projected speed for a shot, derived from the ball data."""
    if bool(s["speed_available"]) and not is_missing(s["estimated_speed_kmh"]):
        return None
    if is_missing(s["end_frame"]):
        return "it is the last candidate shot, so there is no next shot to measure to"
    reasons = []
    if ball_usable_at(s["start_frame"]) is False:
        reasons.append(f"the ball has no position at the shot frame ({fmt_int(s['start_frame'])})")
    if ball_usable_at(s["end_frame"]) is False:
        reasons.append(f"the ball has no position at the next shot frame ({fmt_int(s['end_frame'])})")
    cov = s["tracking_coverage"]
    if MIN_COVERAGE is not None and not is_missing(cov) and cov < MIN_COVERAGE:
        reasons.append(f"only {cov * 100:.0f}% of the interval has a ball position (minimum {MIN_COVERAGE * 100:.0f}%)")
    return " and ".join(reasons) if reasons else "the ETL did not produce an estimate"


def attribution_reason(s) -> str | None:
    """Why a shot has no attributed player, derived from the ball data and the ETL rule."""
    if not is_missing(s["player_id"]):
        return None
    if ball_usable_at(s["start_frame"]) is False:
        return "the ball has no position at the shot frame"
    if ATTRIBUTION:
        return f"no player was within {ATTRIBUTION} player-box heights of the ball"
    return "the ETL's attribution rule did not assign a player"


def page_shots() -> None:
    if SHOTS is None or SHOTS.empty:
        empty_note("Shot statistics are unavailable.")
        return

    shots = SHOTS.sort_values("shot_id").copy()
    shots["Player"] = shots["player_id"].map(player_label)
    avail = shots[shots["speed_available"] & shots["estimated_speed_kmh"].notna()]
    n = len(shots)
    attributed = int(shots["player_id"].notna().sum())
    estimate_rule = (f"need a next shot, the ball at both ends and ≥{MIN_COVERAGE * 100:.0f}% coverage"
                     if MIN_COVERAGE is not None else "conditions set by the ETL")

    kpi_grid([
        ("Candidate shots", fmt_int(n), "", "event frames supplied to the ETL"),
        ("Attributed", fmt_int(attributed), f"/ {n}", "nearest-player heuristic"),
        ("Speed estimates", fmt_int(len(avail)), f"/ {n}", estimate_rule),
        ("Mean est. projected speed", fmt(avail["estimated_speed_kmh"].mean() if len(avail) else None, 1),
         "km/h", "ESTIMATE · not a measured ball speed" if len(avail) else "no shot met the conditions"),
    ])

    card(
        "<b>Estimated projected speed, not verified ball speed.</b> For each candidate shot, the ball's "
        "<i>pixel</i> positions at that shot frame and at the next one are projected onto the court "
        "plane with the homography. The straight-line ground distance between those two points is then "
        "divided by the time between them. This ignores ball height, bounce and curved flight, so it is an "
        "average along a projected path, not the ball's true speed. <b>This dataset contains no verified "
        "(radar or ground-truth) ball speeds.</b>",
        kind="warn",
    )

    left, right = st.columns([1.1, 1])
    with left:
        section("Estimated projected speed by shot", "km/h · colored by attributed player · hatched bars are estimates")
        if avail.empty:
            card(
                f"<b>No speed estimates.</b> None of the {n} candidate shots in this dataset met the ETL's "
                "conditions for a projected speed estimate, so there is nothing to plot. The reason for each "
                "shot is listed below.",
                kind="warn",
            )
        else:
            fig = go.Figure()
            for pid, grp in shots.groupby(shots["player_id"].fillna(-1)):
                pid_v = None if pid == -1 else pid
                fig.add_trace(go.Bar(
                    x=[f"Shot {int(s)}" for s in grp["shot_id"]], y=grp["estimated_speed_kmh"],
                    name=player_label(pid_v),
                    marker=dict(color=player_color(pid_v), cornerradius=4,
                                pattern=dict(shape="/", fgcolor="rgba(10,18,36,0.45)", size=7, fillmode="overlay")),
                    text=[fmt(v, 1) for v in grp["estimated_speed_kmh"]], textposition="outside",
                    textfont=dict(color=TEXT), cliponaxis=False,
                    customdata=np.stack([grp["projected_distance_m"], grp["duration_seconds"],
                                         grp["tracking_coverage"] * 100], axis=-1),
                    hovertemplate="%{x}<br>Est. projected speed %{y:.1f} km/h<br>"
                                  "Projected distance %{customdata[0]:.2f} m<br>"
                                  "Interval %{customdata[1]:.2f} s<br>Coverage %{customdata[2]:.0f}%"
                                  "<extra>%{fullData.name}</extra>",
                ))
            for _, s in shots[~shots.index.isin(avail.index)].iterrows():
                fig.add_annotation(x=f"Shot {int(s['shot_id'])}", y=0, text="N/A", showarrow=False,
                                   yanchor="bottom", font=dict(color=TEXT_MUTED, size=11))
            base_layout(fig, height=360)
            fig.update_layout(bargap=0.45, barmode="overlay")
            fig.update_xaxes(categoryorder="array", categoryarray=[f"Shot {int(s)}" for s in shots["shot_id"]])
            fig.update_yaxes(title="est. projected speed (km/h)", range=[0, avail["estimated_speed_kmh"].max() * 1.25])
            show_chart(fig, key="shot_speed", alt=(
                f"Estimated projected speeds between {fmt(avail['estimated_speed_kmh'].min(), 1)} and "
                f"{fmt(avail['estimated_speed_kmh'].max(), 1)} km/h for {len(avail)} of {n} shots."
            ))
        missing_reasons = [
            f"Shot {int(s['shot_id'])}: no estimate, because {estimate_reason(s)}."
            for _, s in shots.iterrows() if estimate_reason(s)
        ]
        unattributed = [
            f"Shot {int(s['shot_id'])} is unattributed: {attribution_reason(s)}."
            for _, s in shots.iterrows() if attribution_reason(s)
        ]
        if missing_reasons or unattributed:
            st.caption("\n".join(f"- {line}" for line in missing_reasons + unattributed))

    with right:
        threshold_text = (f" Dashed line: the ETL's {MIN_COVERAGE * 100:.0f}% minimum for a speed estimate."
                          if MIN_COVERAGE is not None else "")
        section("Tracking coverage per shot",
                f"Share of frames in each shot interval with a usable ball position.{threshold_text}")
        fig = go.Figure(go.Bar(
            x=[f"Shot {int(s)}" for s in shots["shot_id"]], y=shots["tracking_coverage"] * 100,
            marker=dict(color=[player_color(p) for p in shots["player_id"]], cornerradius=4),
            text=[fmt(v * 100 if not is_missing(v) else None, 0, "%") for v in shots["tracking_coverage"]],
            textposition="outside", textfont=dict(color=TEXT), cliponaxis=False,
            customdata=shots["Player"],
            hovertemplate="%{x} · %{customdata}<br>Coverage %{y:.1f}%<extra></extra>",
        ))
        if MIN_COVERAGE is not None:
            fig.add_hline(y=MIN_COVERAGE * 100, line=dict(color=ACCENT, width=1.5, dash="dash"))
            fig.add_annotation(x=1.01, xref="paper", y=MIN_COVERAGE * 100, text=f"{MIN_COVERAGE * 100:.0f}%<br>min.",
                               showarrow=False, xanchor="left", align="left", font=dict(color=TEXT_MUTED, size=10))
        for _, s in shots[shots["tracking_coverage"].isna()].iterrows():
            fig.add_annotation(x=f"Shot {int(s['shot_id'])}", y=0, text="N/A", showarrow=False,
                               yanchor="bottom", font=dict(color=TEXT_MUTED, size=11))
        base_layout(fig, height=360)
        fig.update_layout(bargap=0.45, showlegend=False, margin=dict(r=56))
        fig.update_yaxes(range=[0, 115], ticksuffix="%", title="coverage")
        cov = shots["tracking_coverage"].dropna()
        meets = f"; {int((cov >= MIN_COVERAGE).sum())} meet the {MIN_COVERAGE * 100:.0f}% minimum" if MIN_COVERAGE is not None else ""
        show_chart(fig, key="shot_cov", alt=(
            f"Interval coverage from {fmt(cov.min() * 100 if len(cov) else None, 0)}% to "
            f"{fmt(cov.max() * 100 if len(cov) else None, 0)}% across {len(cov)} intervals{meets}."
        ))

    section("Shot timeline", "Each bar spans from a candidate shot to the next one and is labelled with the attributed player. The faded final bar runs to the end of the clip because no next shot exists.")
    fig = go.Figure()
    end_time = DURATION_S or (shots["timestamp"].max() + 1)
    seen = set()
    for _, s in shots.iterrows():
        start_t = s["timestamp"]
        dur = s["duration_seconds"] if not is_missing(s["duration_seconds"]) else max(end_time - start_t, 0)
        open_ended = is_missing(s["duration_seconds"])
        name = player_label(s["player_id"])
        fig.add_trace(go.Bar(
            y=["Rally"], x=[dur], base=[start_t], orientation="h",
            marker=dict(color=player_color(s["player_id"]), cornerradius=4,
                        opacity=0.45 if open_ended else 1.0,
                        line=dict(color=SURFACE, width=2)),
            name=name, showlegend=name not in seen, legendgroup=name,
            text=f"S{int(s['shot_id'])} · P{int(s['player_id'])}" if not is_missing(s["player_id"]) else f"S{int(s['shot_id'])}",
            textposition="inside", insidetextanchor="middle",
            textfont=dict(color=TEXT if open_ended or is_missing(s["player_id"]) else "#0A1224", size=12),
            constraintext="none",
            hovertemplate=(f"Shot {int(s['shot_id'])} · {name}<br>"
                           f"Frames {fmt_int(s['start_frame'])}–{fmt_int(s['end_frame'], 'end')}<br>"
                           f"Start {start_t:.2f} s · interval {fmt(s['duration_seconds'], 2, ' s')}<br>"
                           f"Est. projected speed {fmt(s['estimated_speed_kmh'], 1, ' km/h', 'N/A')}<extra></extra>"),
        ))
        seen.add(name)
    gaps = no_position_runs()
    for a, b, status in gaps:
        fig.add_vrect(x0=a / FPS, x1=(b + 1) / FPS, fillcolor=NO_POSITION_FILL[status], line_width=0, layer="below")
    if gaps and len(gaps) <= 4:
        for a, b, _ in gaps:
            fig.add_annotation(x=(a + b + 1) / 2 / FPS, y=1.02, yref="paper", text="no ball position",
                               showarrow=False, font=dict(size=10, color=TEXT_MUTED), yanchor="bottom")
    base_layout(fig, height=210, barmode="overlay")
    fig.update_layout(margin=dict(l=60, r=20, t=40, b=40), legend=dict(y=1.25))
    fig.update_xaxes(title="time (s)", range=[0, end_time])
    fig.update_yaxes(showgrid=False)
    show_chart(fig, key="shot_timeline", alt=(
        f"{n} candidate shots from {fmt(shots['timestamp'].min(), 2)} s to the end of the clip at "
        f"{fmt(end_time, 2)} s; {attributed} attributed; {len(gaps)} stretches with no ball position."
    ))
    if len(gaps) > 4:
        st.caption(f"Shaded bands mark the {len(gaps)} stretches of frames with no ball position.")

    with st.expander("Shot statistics table"):
        table = shots[[
            "shot_id", "Player", "start_frame", "end_frame", "timestamp", "duration_seconds",
            "projected_distance_m", "estimated_speed_kmh", "tracking_coverage", "speed_available",
        ]].rename(columns={
            "shot_id": "Shot", "start_frame": "Start frame", "end_frame": "End frame",
            "timestamp": "Start (s)", "duration_seconds": "Interval (s)",
            "projected_distance_m": "Projected distance (m)",
            "estimated_speed_kmh": "Est. projected speed (km/h)",
            "tracking_coverage": "Coverage", "speed_available": "Estimate available",
        })
        st.dataframe(
            table, width="stretch", hide_index=True,
            column_config={
                "Start (s)": st.column_config.NumberColumn(format="%.2f"),
                "Interval (s)": st.column_config.NumberColumn(format="%.2f"),
                "Projected distance (m)": st.column_config.NumberColumn(format="%.2f"),
                "Est. projected speed (km/h)": st.column_config.NumberColumn(format="%.1f"),
                "Coverage": st.column_config.NumberColumn(format="percent"),
                "End frame": st.column_config.NumberColumn(format="%d"),
            },
            alt=f"Shot statistics for {n} candidate shots from shot_statistics.csv.",
        )
        st.caption("Empty cells are values the ETL could not compute. They are shown as missing, never filled in.")


# ---------------------------------------------------------------------------
# Page 4 — Rally Replay
# ---------------------------------------------------------------------------

NO_POSITION_TEXT = {
    dl.MISSING: "Ball missing in this frame",
    dl.REJECTED: "Ball detection rejected in this frame",
}


def replay_figures(frame: int, trail: int) -> tuple[go.Figure, go.Figure, go.Figure]:
    lo = frame - trail

    # Court panel: players only, in meters.
    court = court_figure(height=640)
    court.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    if PLAYERS is not None:
        for pid in PLAYER_IDS:
            pdf = PLAYERS[(PLAYERS["player_id"] == pid)]
            hist = pdf[(pdf["frame"] <= frame) & (pdf["frame"] >= lo)].dropna(subset=["court_x_m", "court_y_m"])
            cur = pdf[pdf["frame"] == frame].dropna(subset=["court_x_m", "court_y_m"])
            color = player_color(pid)
            court.add_trace(go.Scatter(
                x=hist["court_x_m"], y=hist["court_y_m"], mode="lines",
                line=dict(color=hex_to_rgba(color, 0.6), width=2), showlegend=False, hoverinfo="skip",
            ))
            if not cur.empty:
                r = cur.iloc[0]
                court.add_trace(go.Scatter(
                    x=[r["court_x_m"]], y=[r["court_y_m"]], mode="markers+text",
                    marker=dict(color=color, size=16, line=dict(color=SURFACE, width=2)),
                    text=[f"P{pid}"], textposition="middle right", textfont=dict(color=TEXT, size=12),
                    name=player_label(pid),
                    hovertemplate=f"{player_label(pid)}<br>x %{{x:.2f}} m · y %{{y:.2f}} m"
                                  f"<br>speed {fmt(r['speed_kmh'], 2, ' km/h')}<extra></extra>",
                ))

    # Image panel: ball (and the players' image positions), in pixels.
    image = image_figure(height=400)
    image.update_layout(margin=dict(l=56, r=16, t=40, b=44))
    if BALL is not None:
        hist = BALL[(BALL["frame"] <= frame) & (BALL["frame"] >= lo) & BALL["usable"]]
        image.add_trace(go.Scatter(
            x=hist["ball_x"], y=hist["ball_y"], mode="lines+markers",
            line=dict(color=hex_to_rgba(BALL_COLOR, 0.5), width=2),
            marker=dict(
                size=6, color=hex_to_rgba(BALL_COLOR, 0.7),
                symbol=["circle" if s == dl.OBSERVED else "diamond-open" for s in hist["status"]],
            ),
            showlegend=False, hoverinfo="skip",
        ))
        cur = BALL[BALL["frame"] == frame]
        if not cur.empty and bool(cur.iloc[0]["usable"]):
            r = cur.iloc[0]
            estimated = r["status"] != dl.OBSERVED
            image.add_trace(go.Scatter(
                x=[r["ball_x"]], y=[r["ball_y"]], mode="markers",
                marker=dict(color=BALL_COLOR, size=14, symbol="diamond" if estimated else "circle",
                            line=dict(color="#FFFFFF", width=2)),
                name="Ball (interpolated)" if estimated else "Ball (observed)",
                hovertemplate="Ball<br>x %{x:.0f} px · y %{y:.0f} px<br>" + r["status"] + "<extra></extra>",
            ))
        else:
            status = cur.iloc[0]["status"] if not cur.empty else dl.MISSING
            image.add_annotation(x=IMAGE_W / 2, y=IMAGE_H * 0.055, text=NO_POSITION_TEXT.get(status, "Ball missing in this frame"),
                                 showarrow=False, font=dict(color=TEXT_MUTED, size=13))
    if PLAYERS is not None:
        for pid in PLAYER_IDS:
            cur = PLAYERS[(PLAYERS["player_id"] == pid) & (PLAYERS["frame"] == frame)].dropna(subset=["pixel_x", "pixel_y"])
            if not cur.empty:
                r = cur.iloc[0]
                image.add_trace(go.Scatter(
                    x=[r["pixel_x"]], y=[r["pixel_y"]], mode="markers+text",
                    marker=dict(color=player_color(pid), size=12, symbol="square",
                                line=dict(color=SURFACE, width=2)),
                    text=[f"P{pid}"], textposition="middle right", textfont=dict(color=TEXT, size=11),
                    name=player_label(pid),
                    hovertemplate=f"{player_label(pid)}<br>x %{{x:.0f}} px · y %{{y:.0f}} px<extra></extra>",
                ))

    # Timeline: player speed (km/h) with a cursor at the current frame.
    timeline = go.Figure()
    if PLAYERS is not None:
        for pid in PLAYER_IDS:
            pdf = PLAYERS[PLAYERS["player_id"] == pid].sort_values("timestamp")
            timeline.add_trace(go.Scatter(
                x=pdf["timestamp"], y=pdf["speed_kmh"], mode="lines", name=player_label(pid),
                line=dict(color=player_color(pid), width=1.5),
                hovertemplate="%{x:.2f} s · %{y:.1f} km/h<extra>" + player_label(pid) + "</extra>",
            ))
    for a, b, status in no_position_runs():
        timeline.add_vrect(x0=a / FPS, x1=(b + 1) / FPS, fillcolor=NO_POSITION_FILL[status], line_width=0, layer="below")
    timeline.add_vline(x=frame / FPS, line=dict(color=ACCENT, width=2))
    base_layout(timeline, height=220, hovermode="x unified")
    timeline.update_layout(margin=dict(l=56, r=16, t=40, b=40))
    timeline.update_xaxes(title="time (s)", range=[0, DURATION_S or None])
    timeline.update_yaxes(title="speed (km/h)", rangemode="tozero")
    return court, image, timeline



def page_replay() -> None:
    su.render_etl_replay(SELECTED_CLIP, dl.REPO_ROOT, page_tracking_charts)


def page_tracking_charts() -> None:
    if IS_SYNTHETIC and SELECTED_CLIP.kind == "synthetic":
        from public_replay import build_payload, render_html
        from streamlit.components.v1 import html as component_html

        try:
            payload = build_payload(BALL, PLAYERS, SHOTS, CALIBRATION, FPS, IMAGE_W, IMAGE_H)
        except ValueError:
            st.warning("Synthetic replay data is unavailable; use the frame inspector below.")
        else:
            component_html(render_html(payload), height=660, scrolling=True)
        with st.expander("Frame inspector · native tracking charts", expanded=False):
            st.caption("Independent frame inspection controls; not linked to the browser replay above.")
            page_frame_inspector()
        return
    page_frame_inspector()


def page_frame_inspector() -> None:
    if BALL is None and PLAYERS is None:
        empty_note("Tracking data is unavailable.")
        return

    source = BALL if BALL is not None else PLAYERS
    assert source is not None  # guarded above
    fmin, fmax = int(source["frame"].min()), int(source["frame"].max())

    if "replay_frame" not in st.session_state:
        st.session_state.replay_frame = fmin
    if "_replay_jump" in st.session_state:  # set at the end of a playback run
        st.session_state.replay_frame = st.session_state.pop("_replay_jump")
    # Keep the frame inside the selected dataset's range after a dataset switch.
    st.session_state.replay_frame = int(min(max(st.session_state.replay_frame, fmin), fmax))

    c1, c2, c3 = st.columns([4, 1.2, 1.3])
    with c1:
        st.slider("Frame", fmin, fmax, key="replay_frame")
    with c2:
        trail = st.slider("Trail (frames)", 0, 90, 30, step=5)
    with c3:
        step_label = st.selectbox("Playback step", ["Every frame", "Every 2nd frame", "Every 4th frame"], index=1)
        play = st.button("▶ Play", width="stretch", help="Animate from the current frame to the end of the rally.")

    card(
        "The two panels use <b>separate coordinate systems</b> on purpose. The court panel shows players in "
        "<b>meters</b> after the homography. The image panel shows the ball (and the players' image positions) in "
        "<b>pixels</b>. Ball positions are never projected onto the court here, because a homography cannot "
        "recover the height of an airborne ball.",
        kind="info",
    )

    info_slot = st.empty()
    left, right = st.columns([1, 1.35])
    with left:
        section("Court view · players", "Court coordinates (m) after homography and smoothing")
        court_slot = st.empty()
    with right:
        section("Camera view · ball tracking", f"Image coordinates (px), origin top-left, {IMAGE_W} × {IMAGE_H} frame")
        image_slot = st.empty()
        section("Rally timeline", "Player speed (km/h). The green cursor marks the current frame and shaded bands mark frames with no ball position.")
        timeline_slot = st.empty()

    def render(frame: int, live: bool = False) -> None:
        court, image, timeline = replay_figures(frame, trail)
        ball_row = BALL[BALL["frame"] == frame] if BALL is not None else pd.DataFrame()
        status = ball_row.iloc[0]["status"] if not ball_row.empty else "n/a"
        shot_txt = "—"
        if SHOTS is not None and not SHOTS.empty:
            started = SHOTS[SHOTS["start_frame"] <= frame]
            if not started.empty:
                s = started.sort_values("start_frame").iloc[-1]
                shot_txt = f"S{int(s['shot_id'])} · {player_label(s['player_id'])}"
        speeds = []
        if PLAYERS is not None:
            for pid in PLAYER_IDS:
                r = PLAYERS[(PLAYERS["player_id"] == pid) & (PLAYERS["frame"] == frame)]
                speeds.append((f"P{pid} speed", fmt(r["speed_kmh"].iloc[0] if not r.empty else None, 1), "km/h", ""))
        with info_slot.container():
            kpi_grid([
                ("Frame", f"{frame}", f"/ {fmax}", ""),
                ("Time", fmt(frame / FPS, 2), "s", ""),
                ("Ball", status, "", ""),
                ("Shot interval", shot_txt, "", ""),
                *speeds,
            ])
        suffix = "_live" if live else ""
        cfg = {"displaylogo": False}
        court_slot.plotly_chart(court, width="stretch", config=cfg, key=f"rc{suffix}_{frame}",
                                alt=f"Frame {frame}: player positions on the court in meters.")
        image_slot.plotly_chart(image, width="stretch", config=cfg, key=f"ri{suffix}_{frame}",
                                alt=f"Frame {frame}: ball status {status}, shown in image pixel coordinates.")
        timeline_slot.plotly_chart(timeline, width="stretch", config=cfg, key=f"rt{suffix}_{frame}",
                                   alt=f"Player speed over the rally with the cursor at {frame / FPS:.2f} s.")

    if play:
        step = {"Every frame": 1, "Every 2nd frame": 2, "Every 4th frame": 4}[step_label]
        delay = step / FPS if FPS else 0.066
        sequence = list(range(st.session_state.replay_frame, fmax + 1, step))
        if not sequence or sequence[-1] != fmax:
            sequence.append(fmax)  # always finish on the final frame
        for f in sequence:
            render(f, live=True)
            time.sleep(delay)
        st.session_state["_replay_jump"] = fmax
        st.rerun()
    else:
        render(st.session_state.replay_frame)

    player_swatches = "".join(
        f'<span><span class="cv-swatch" style="background:{player_color(pid)};"></span>{player_label(pid)}</span>'
        for pid in PLAYER_IDS
    )
    st.markdown(
        '<div class="cv-legend">'
        f'<span><span class="cv-swatch" style="background:{BALL_COLOR};border-radius:50%;"></span>Observed ball</span>'
        f'<span><span class="cv-swatch" style="background:{BALL_COLOR};transform:rotate(45deg) scale(.85);"></span>'
        "Interpolated ball (estimate)</span>"
        f"{player_swatches}"
        "</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Playback renders each frame on the server, so on-screen speed depends on your connection "
        "and is not guaranteed to match real time."
    )


# ---------------------------------------------------------------------------
# Page 5 — Data Quality
# ---------------------------------------------------------------------------


def page_quality() -> None:
    if BALL is None:
        empty_note("Ball tracking data is unavailable.")
        return

    counts = status_counts()
    total = int(q("total_frames", len(BALL)))
    raw = int(q("original_ball_detections", int(BALL["detected"].sum())))
    rejected = int(q("ball_outliers_removed", int(BALL["outlier"].sum())))
    interp = int(q("interpolated_frames", int(BALL["interpolated"].sum())))
    usable = int(q("usable_ball_frames", int(BALL["usable"].sum())))
    missing = int(q("missing_ball_frames", total - usable))
    raw_rate = q("original_detection_rate_pct", raw / total * 100 if total else None)
    usable_rate = q("usable_detection_rate_pct", usable / total * 100 if total else None)
    replaced = int(counts[dl.REJECTED_INTERPOLATED])

    kpi_grid([
        ("Raw detections", fmt_int(raw), f"/ {total}",
         f"{fmt(raw_rate, 2)}% of frames · {fmt_int(counts[dl.OBSERVED])} kept as observed"),
        ("No raw detection", fmt_int(total - raw), "", "frames without a valid ball box"),
        ("Rejected", fmt_int(rejected), "",
         f"outliers: isolated jumps > {MAX_JUMP} px" if MAX_JUMP else "flagged as outliers by the ETL"),
        ("Interpolated", fmt_int(interp), "",
         (f"gaps of ≤ {MAX_GAP} frames, linear" if MAX_GAP else "linear interpolation")
         + (f" · {replaced} replace rejected" if replaced else "")),
        ("Usable after ETL", fmt_int(usable), f"/ {total}", f"{fmt(usable_rate, 2)}% of frames"),
        ("Missing after ETL", fmt_int(missing), "", "no position in the final output"),
    ])

    left, right = st.columns([1, 1])
    with left:
        section("Original vs processed ball coverage", "How each ETL step changes the count of usable ball frames")
        fig = go.Figure(go.Waterfall(
            orientation="v",
            x=["Raw<br>detections", "Rejected<br>outliers", "Interpolated", "Usable<br>after ETL"],
            measure=["absolute", "relative", "relative", "total"],
            y=[raw, -rejected, interp, usable],
            text=[f"{raw}", f"−{rejected}" if rejected else "0", f"+{interp}", f"{usable}"],
            textposition="outside", textfont=dict(color=TEXT),
            connector=dict(line=dict(color=BORDER, width=1)),
            increasing=dict(marker=dict(color=STATUS_COLORS[dl.INTERPOLATED])),
            decreasing=dict(marker=dict(color=STATUS_COLORS[dl.REJECTED_INTERPOLATED])),
            totals=dict(marker=dict(color=STATUS_COLORS[dl.OBSERVED])),
            hovertemplate="%{text} frames<extra></extra>",
            cliponaxis=False,
        ))
        fig.add_hline(y=total, line=dict(color=TEXT_MUTED, width=1, dash="dot"),
                      annotation_text=f"{total} total frames", annotation_font=dict(color=TEXT_MUTED, size=11),
                      annotation_position="top left")
        base_layout(fig, height=360, showlegend=False)
        fig.update_xaxes(tickangle=0)
        low = min(raw - rejected, usable)
        truncated = total > 0 and (max(raw, usable) - low) / total < 0.1  # changes too small to see from zero
        fig.update_yaxes(range=[low * 0.9 if truncated else 0, total * 1.04], title="frames")
        show_chart(fig, key="dq_waterfall", alt=(
            f"{raw} raw detections, {rejected} rejected and {interp} interpolated give {usable} usable "
            f"frames of {total} ({fmt(usable_rate, 1)}%)."
        ))
        if truncated:
            st.caption("The y-axis starts above zero so the small changes are visible.")

    with right:
        section("Frame-by-frame ball status", "Each cell is one frame. Colour, pattern and label show how the position was obtained.")
        fig = go.Figure()
        for status in dl.STATUS_ORDER:
            sub = BALL[BALL["status"] == status]
            fig.add_trace(go.Bar(
                x=[1] * len(sub), base=sub["frame"], y=["Ball"] * len(sub), orientation="h",
                marker=status_marker(status),
                name=f"{status} ({counts[status]})", customdata=sub["frame"],
                hovertemplate="Frame %{customdata}<br>" + status + "<extra></extra>",
                width=0.6,
            ))
        if PLAYERS is not None:
            for pid in PLAYER_IDS:
                pdf = PLAYERS[PLAYERS["player_id"] == pid]
                for sub, status in ((pdf[pdf["detected"]], dl.OBSERVED), (pdf[~pdf["detected"]], dl.MISSING)):
                    if sub.empty:
                        continue
                    fig.add_trace(go.Bar(
                        x=[1] * len(sub), base=sub["frame"], y=[player_label(pid)] * len(sub), orientation="h",
                        marker=status_marker(status), showlegend=False,
                        customdata=sub["frame"], width=0.6,
                        hovertemplate="Frame %{customdata}<br>" + player_label(pid) + ": " + status + "<extra></extra>",
                    ))
        base_layout(fig, height=380, barmode="overlay")
        fig.update_layout(legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), margin=dict(t=96, b=44))
        fig.update_xaxes(title="frame", range=[-1, total + 1])
        fig.update_yaxes(categoryorder="array",
                         categoryarray=[player_label(p) for p in reversed(PLAYER_IDS)] + ["Ball"], showgrid=False)
        show_chart(fig, key="dq_strip", alt="Ball status per frame: " + ", ".join(
            f"{counts[s]} {s.lower()}" for s in dl.STATUS_ORDER) + ".")
        st.caption(" · ".join(f"**{s} ({counts[s]})**: {dl.STATUS_DESCRIPTIONS[s]}" for s in dl.STATUS_ORDER))

    section(
        "Observed vs reconstructed ball positions",
        "Image coordinates (px) over time. Circles are detector observations, diamonds are interpolated estimates, "
        "crosses mark rejected detections replaced by interpolation, and shaded bands are frames with no position "
        "(gray: missing, magenta: rejected).",
    )
    axis = st.radio("Coordinate", ["ball_y (vertical, px)", "ball_x (horizontal, px)"], horizontal=True)
    col = "ball_y" if axis.startswith("ball_y") else "ball_x"
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=BALL["frame"], y=BALL[col], mode="lines", line=dict(color=GRID, width=2),
        connectgaps=False, showlegend=False, hoverinfo="skip",
    ))
    marker_spec = {
        dl.OBSERVED: dict(symbol="circle", size=6),
        dl.INTERPOLATED: dict(symbol="diamond", size=11),
        dl.REJECTED_INTERPOLATED: dict(symbol="x", size=12),
    }
    for status, spec in marker_spec.items():
        sub = BALL[BALL["status"] == status]
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=sub["frame"], y=sub[col], mode="markers", name=status,
            marker=dict(color=STATUS_COLORS[status], line=dict(color=SURFACE, width=1), **spec),
            hovertemplate="Frame %{x}<br>" + col + " %{y:.1f} px<br>" + status + "<extra></extra>",
        ))
    gaps = no_position_runs()
    label_gaps = len(gaps) <= 6
    for a, b, status in gaps:
        fig.add_vrect(x0=a - 0.5, x1=b + 0.5, fillcolor=NO_POSITION_FILL[status], line_width=0, layer="below")
        if label_gaps:
            word = status.lower()
            fig.add_annotation(x=(a + b) / 2, y=1.0, yref="paper", text=f"{word} {a}–{b}" if b > a else f"{word} {a}",
                               showarrow=False, font=dict(size=10, color=TEXT_MUTED), yanchor="bottom")
    base_layout(fig, height=360, hovermode="closest")
    fig.update_xaxes(title="frame")
    fig.update_yaxes(title=f"{col} (px)", autorange="reversed" if col == "ball_y" else True)
    show_chart(fig, key="dq_recon", alt=(
        f"Ball {col} per frame: {counts[dl.OBSERVED]} observed, {counts[dl.INTERPOLATED] + replaced} interpolated, "
        f"{counts[dl.MISSING] + counts[dl.REJECTED]} without a position in {len(gaps)} stretches."
    ))
    notes = []
    if not label_gaps:
        notes.append(f"{len(gaps)} stretches have no position; see the gap inventory below for their frames.")
    if replaced:
        notes.append("Rejected frames are drawn at their interpolated replacement position. The ETL output does not "
                     "keep the original rejected coordinate, so it cannot be plotted.")
    if notes:
        st.caption(" ".join(notes))

    left, right = st.columns([1, 1])
    with left:
        section("Gap inventory", "Contiguous runs of frames without an observation, and how the ETL handled them")
        no_obs = ~BALL["status"].eq(dl.OBSERVED)
        rows = []
        for a, b in dl.runs(no_obs, BALL["frame"]):
            seg = BALL[(BALL["frame"] >= a) & (BALL["frame"] <= b)]
            cause = "Rejected (outlier)" if seg["outlier"].all() else (
                "No detection + rejected" if seg["outlier"].any() else "No detection")
            handled = "Interpolated" if seg["interpolated"].all() else (
                "Partly interpolated" if seg["interpolated"].any() else "Left missing")
            rows.append({"Frames": f"{a}–{b}" if b > a else f"{a}", "Length": f"{b - a + 1} ({(b - a + 1) / FPS:.2f} s)",
                         "Cause": cause, "ETL outcome": handled})
        gap_table = pd.DataFrame(rows, columns=["Frames", "Length", "Cause", "ETL outcome"])
        st.dataframe(gap_table, width="stretch", hide_index=True,
                     alt=f"{len(rows)} gaps without an observation; "
                         f"{int((gap_table['ETL outcome'] == 'Interpolated').sum())} fully interpolated.")
        rule = (f"The ETL fills only gaps of up to {MAX_GAP} frames that have a position on both sides. "
                if MAX_GAP else "The ETL fills only short gaps that have a position on both sides. ")
        st.caption(rule + "Longer gaps, and gaps at the start or end of the clip, stay missing.")
    with right:
        section("Player tracking quality")
        if PLAYERS is not None:
            table = {}
            for pid in PLAYER_IDS:
                pdf = PLAYERS[PLAYERS["player_id"] == pid]
                shift = np.hypot(pdf["court_x_m"] - pdf["raw_court_x_m"], pdf["court_y_m"] - pdf["raw_court_y_m"])
                table[player_label(pid)] = {
                    "Frames": fmt_int(len(pdf)),
                    "Detected frames": fmt_int(pdf["detected"].sum()),
                    "Coverage": fmt(pdf["detected"].mean() * 100 if len(pdf) else None, 1, "%"),
                    "Speed values missing": fmt_int(pdf["speed_kmh"].isna().sum()),
                    "Mean smoothing shift (m)": fmt(shift.mean(), 3),
                    "Max smoothing shift (m)": fmt(shift.max(), 3),
                }
            st.dataframe(pd.DataFrame(table).rename_axis("Metric").reset_index(), width="stretch", hide_index=True,
                         alt="Player detection coverage and smoothing shift per player.")
            window = f"{SMOOTHING}-frame " if SMOOTHING else ""
            st.caption(
                f"Smoothing shift is the distance between each raw homography position and its {window}"
                "rolling-average position. A missing speed value is expected on each player's first frame."
            )
        if IS_SYNTHETIC:
            ground_truth = "The ground truth file in <code>public_sample/</code> is kept back for evaluation. "
        elif IS_REAL:
            ground_truth = ("Annotated ground truth for this rally is kept in the private research repository "
                            "and is not used here. ")
        else:
            ground_truth = ""
        card(
            "<b>Limitations.</b> Interpolated positions are estimates, not observations. Higher coverage does "
            f"not mean higher positional accuracy. {ground_truth}This dashboard does not report any "
            "reconstruction-accuracy figures.",
            kind="warn",
        )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

UI = SimpleNamespace(
    section=section, card=card, kpi_grid=kpi_grid, base_layout=base_layout, show_chart=show_chart,
    fmt=fmt, fmt_int=fmt_int, hex_to_rgba=hex_to_rgba, banner=banner,
    TEXT=TEXT, TEXT_MUTED=TEXT_MUTED, SURFACE=SURFACE, ACCENT=ACCENT, selected_label=SELECTED_CLIP.match_name if IS_RESEARCH_CLIP else SPEC.label,
)

def page_architecture() -> None:
    import architecture_page
    architecture_page.render()
    show_pipeline_architecture()


def page_replay_dashboard() -> None:
    page_replay()
    st.divider()
    st.header("Rally analytics")
    sections = {
        "Match Overview": page_overview,
        "Player Analytics": page_players,
        "Shot Analytics": page_shots,
        "Data Quality": page_quality,
    }
    active = st.radio("Analytics section", list(sections), horizontal=True,
                      key="cv_etl_analytics")
    sections[active]()


def page_research_system() -> None:
    active = st.radio("Project documentation", ["Research & Model Evaluation", "System Architecture"],
                      horizontal=True, key="cv_project_documentation")
    if active == "System Architecture":
        page_architecture()
    else:
        research_page.render(UI)


ROUTES = {
    "Replay Dashboard": page_replay_dashboard,
    "Research & System": page_research_system,
}

ROUTES[page]()

if IS_PROJECT_WIDE:
    footer_data = "Project-wide research and system documentation · independent of selected rally"
else:
    footer_kind = " · synthetic demo dataset" if IS_SYNTHETIC else " · private local dataset" if IS_REAL else ""
    footer_data = f"Data: {SPEC.label} (<code>{SPEC.data_dir.name}/</code>){footer_kind}"
st.markdown(
    f'<div style="margin-top:2.5rem;padding-top:1rem;border-top:1px solid {BORDER};'
    f'color:{TEXT_MUTED};font-size:.75rem;">CourtVision · DS2022 Data Project 1 · {footer_data}</div>',
    unsafe_allow_html=True,
)
