"""Research & Model Evaluation page.

Renders the aggregate research results imported by ``import_research.py``.
The page reuses the app's styling helpers, passed in as ``ui`` by ``app.py``,
so it looks the same as every other page. Every number shown comes from the
imported tables or manifest; nothing is typed in by hand.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import research_data as rd

TITLE = "Research & Model Evaluation"
SLUG = "research"

# Method families. The three hues passed the palette's color-vision and
# contrast checks against the dark surface; neutral gray marks the original
# pipeline. Within a chart, precision and recall are told apart by pattern
# (solid vs hatched), never by color alone.
FAMILY_COLORS = {"Original pipeline": "#93A3BD", "Tracking V1": "#D65DB1", "WASB": "#3D8FE6", "TrackNetV2": "#C98A12"}
SCOPE_LABELS = {
    rd.DEV_SCOPE: "Development rally",
    "independent_001": "Diagnostic rally 1",
    "independent_002": "Diagnostic rally 2",
    rd.POOL_SCOPE: "Diagnostic pool",
    "newer_rallies_pooled": "Diagnostic pool",
    "all_three_pooled": "All three rallies",
}
HATCH = dict(shape="/", fgcolor="rgba(10,18,36,0.6)", size=6, fillmode="overlay")
SWEEP_STYLE = {
    "WASB original (non-overlapping)": dict(color=FAMILY_COLORS["WASB"], dash="dot", symbol="circle-open"),
    "WASB maximum (overlapping)": dict(color=FAMILY_COLORS["WASB"], dash="solid", symbol="circle"),
    "TrackNetV2": dict(color=FAMILY_COLORS["TrackNetV2"], dash="solid", symbol="diamond"),
}
# Label placement for the precision-recall chart (offsets in pixels).
FULL_LABELS = {"original_ai": "top right", "original_etl": "bottom right", "tracking_v1": "top center"}
ZOOM_CALLOUTS = {
    "tracknetv2_0.50": (30, -18), "wasb_original_0.30": (-48, -26), "wasb_maximum_0.50": (8, -42),
    "wasb_maximum_0.30": (40, -14), "wasb_original_0.30_recovery_v1": (-24, 30),
}


def set_pool_label(frames: int) -> None:
    """Name the pooled scope after its actual frame count."""
    SCOPE_LABELS[rd.POOL_SCOPE] = SCOPE_LABELS["newer_rallies_pooled"] = f"Pooled {frames} frames"


def short_label(label: str) -> str:
    return (str(label).replace("Original AI (raw YOLOv5)", "Original AI").replace("WASB original ", "WASB ")
            .replace("WASB maximum ", "WASB max ").replace(" + Cached Recovery V1", " + recovery"))


def log_ticks(values, axis_min: float = 1.0, steps: tuple[int, ...] = (1, 2, 5)) -> list[float]:
    """Readable tick values for a log axis that spans ``values`` (1-2-5 by default, powers of ten with steps=(1,))."""
    top = max(float(np.nanmax(values)), axis_min)
    ticks = [m * 10 ** e for e in range(0, 5) for m in steps]
    return [t for t in ticks if axis_min <= t <= top * 4]


@st.cache_data(show_spinner=False, max_entries=4)
def load(fingerprint: str) -> rd.ResearchData | None:
    """Load imported research data; ``fingerprint`` changes whenever a file changes."""
    return rd.load_research()


def render(ui) -> None:
    data = load(rd.fingerprint())
    ui.banner(
        "Research data · aggregate evaluation",
        "Aggregate detector-evaluation results from the historical research workspace. "
        "They are in-sample diagnostic evidence, not independent validation, and they do not depend on "
        "the rally selected in the sidebar.",
    )
    if data is None:
        ui.card(
            "<b>Research data is not available here.</b> This page reads aggregate evaluation results "
            "that are imported from the historical research workspace. Without aggregate results, deployments include "
            "only the synthetic rally dataset, so the other pages keep working without it. To import the "
            "results on a machine that has the research repository, run:",
            kind="warn",
        )
        st.code("python dashboard/import_research.py --source ../courtvision", language="bash")
        return
    for problem in data.problems:
        st.warning(problem)
    set_pool_label(int(data.manifest["pool"]["frames"]))

    _overview(ui, data)
    _performance(ui, data)
    _generalization(ui, data)
    _reconstruction(ui, data)
    _decisions(ui, data)
    _methodology(ui, data)


# ---------------------------------------------------------------------------
# Research overview
# ---------------------------------------------------------------------------


def _overview(ui, data: rd.ResearchData) -> None:
    m = data.manifest
    datasets = m["datasets"]
    pool = m["pool"]
    dev = [d for d in datasets if d["role"].startswith("Development")]
    diag = [d for d in datasets if d["role"].startswith("Diagnostic")]
    total = sum(d["frames"] for d in datasets)
    visible = sum(d["visible"] for d in datasets)
    uncertain = sum(d["uncertain"] for d in datasets)
    not_visible = sum(d["not_visible"] for d in datasets)
    baseline = next(d for d in m["decisions"] if d["subject"] == "Original ETL")
    successor = next(d for d in m["decisions"] if d["subject"] == "WASB maximum 0.50")

    ui.section("Research overview", "Annotated evaluation rallies behind the detector research")
    ui.kpi_grid([
        ("Development rallies", ui.fmt_int(len(dev)), "", f"{ui.fmt_int(sum(d['frames'] for d in dev))} annotated frames"),
        ("Diagnostic rallies", ui.fmt_int(len(diag)), "", f"{ui.fmt_int(pool['frames'])} annotated frames, pooled"),
        ("Annotated frames", ui.fmt_int(total), "",
         f"{visible} visible · {uncertain} uncertain · {not_visible} not visible"),
        ("Approved baseline", baseline["subject"], "", baseline["decision"].lower()),
        ("Experimental successor", short_label(successor["subject"]), "", "selected; not promoted"),
    ])
    same = dev[0].get("same_as_dashboard_dataset") if dev else None
    same_text = (" The development rally is the same broadcast rally as the <b>Real broadcast rally</b> dataset. "
                 "Its annotations are used only here, never on the rally pages." if same else "")
    ui.card(
        "<b>Research datasets are separate from the rally analytics dataset.</b> The rally pages show ETL output "
        f"for the rally selected in the sidebar (<b>{ui.selected_label}</b>), which has no ground truth. This page "
        "shows how detectors scored against hand-annotated ball positions on the rallies below." + same_text,
        kind="info",
    )
    table = pd.DataFrame([{
        "Rally": d["label"], "Role": d["role"], "Annotated frames": d["frames"], "Visible": d["visible"],
        "Uncertain": d["uncertain"], "Not visible": d["not_visible"],
        "Frame size": f"{d['width']} × {d['height']}", "FPS": round(d["fps"], 2),
    } for d in datasets])
    st.dataframe(table, hide_index=True, width="stretch",
                 alt="Annotated research rallies with their roles and frame counts.")


# ---------------------------------------------------------------------------
# Detector performance
# ---------------------------------------------------------------------------


def _performance(ui, data: rd.ResearchData) -> None:
    pool_counts = data.manifest["pool"]
    ui.section(
        "Detector performance",
        f"Every row was scored on the same {pool_counts['frames']} annotated frames ({pool_counts['visible']} visible) "
        f"with the same annotations and evaluator. A prediction is correct within {rd.TOLERANCE_PX} px. Precision "
        "values are <b>confirmed precision</b>, which counts predictions on frames annotated as not visible as false.",
    )
    head = rd.headline(data)
    head["short"] = head["label"].map(short_label)
    head["color"] = head["family"].map(FAMILY_COLORS)
    status = {mid: meta["status"] for mid, meta in data.methods.items()}

    rows = st.segmented_control("Rows", ["Headline methods", "All thresholds and variants"],
                                default="Headline methods", required=True, key="research_rows")
    table = head if rows == "Headline methods" else rd.pool(data)
    view = pd.DataFrame({
        "Method": table["label"].map(short_label), "Family": table["family"],
        "Threshold": table["threshold"].map(lambda t: "—" if pd.isna(t) else f"{t:.2f}"),
        "Status": table["method_id"].map(status),
        "Confirmed precision @10 px": table["confirmed_precision_10_pct"], "Recall @10 px": table["recall_10_pct"],
        "F1": table["f1_10_pct"], "Coverage": table["coverage_pct"], "RMSE (px)": table["rmse_px"],
        "Max error (px)": table["max_error_px"], "Correct": table["correct_10"],
        "False": table["false_predictions_10"], "Missed visible": table["missing_visible"],
        "Predictions": table["predictions"],
    })
    pct = dict(min_value=0, max_value=100, format="%.1f%%")
    st.dataframe(
        view, hide_index=True, width="stretch",
        column_config={
            "Method": st.column_config.TextColumn(pinned=True),
            "Confirmed precision @10 px": st.column_config.ProgressColumn(**pct),
            "Recall @10 px": st.column_config.ProgressColumn(**pct),
            "F1": st.column_config.NumberColumn(format="%.1f%%", help="Harmonic mean of confirmed precision and recall"),
            "Coverage": st.column_config.NumberColumn(format="%.1f%%", help="Frames with any prediction, right or wrong"),
            "RMSE (px)": st.column_config.NumberColumn(format="%.2f", help="Image pixels, pooled over every visible prediction"),
            "Max error (px)": st.column_config.NumberColumn(format="%.1f"),
        },
        alt=f"Detector comparison on the {pool_counts['frames']}-frame diagnostic pool, sortable by any metric.",
    )

    left, right = st.columns([1.15, 1])
    with left:
        ui.section("Confirmed precision and recall", f"Correct within {rd.TOLERANCE_PX} px · solid bars: confirmed precision · hatched bars: recall")
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=head["short"], y=head["confirmed_precision_10_pct"], marker=dict(color=head["color"], cornerradius=3),
            showlegend=False, customdata=head["label"],
            hovertemplate="%{customdata}<br>Confirmed precision %{y:.2f}%<extra></extra>",
        ))
        fig.add_trace(go.Bar(
            x=head["short"], y=head["recall_10_pct"], marker=dict(color=head["color"], pattern=HATCH, cornerradius=3),
            showlegend=False, customdata=head["label"], hovertemplate="%{customdata}<br>Recall %{y:.2f}%<extra></extra>",
        ))
        for name, pattern in (("Confirmed precision", None), ("Recall", HATCH)):
            fig.add_trace(go.Bar(x=[None], y=[None], name=name, marker=dict(color=ui.TEXT_MUTED, pattern=pattern or {})))
        ui.base_layout(fig, height=400, barmode="group")
        fig.update_layout(bargap=0.25, bargroupgap=0.08, margin=dict(t=56, b=80))
        fig.update_yaxes(range=[0, 105], ticksuffix="%", title=f"correct within {rd.TOLERANCE_PX} px")
        fig.update_xaxes(tickangle=-30)
        best_recall = head.loc[head["recall_10_pct"].idxmax()]
        worst = head.loc[head["confirmed_precision_10_pct"].idxmin()]
        floor = head.drop(worst.name)["confirmed_precision_10_pct"].min()
        ui.show_chart(fig, "research_pr_bars", alt=(
            f"Confirmed precision is at least {floor:.1f}% for every method except {worst['short']} "
            f"({worst['confirmed_precision_10_pct']:.1f}%); recall is highest for "
            f"{best_recall['short']} at {best_recall['recall_10_pct']:.1f}%."))
    with right:
        ui.section("Coverage versus recall", "Coverage: any prediction ÷ all frames. Recall: correct predictions ÷ visible frames.")
        order = head.sort_values("coverage_pct")
        fig = go.Figure()
        for _, r in order.iterrows():
            fig.add_trace(go.Scatter(
                x=[r["recall_10_pct"], r["coverage_pct"]], y=[r["short"], r["short"]], mode="lines",
                line=dict(color=ui.hex_to_rgba(r["color"], 0.55), width=3), showlegend=False, hoverinfo="skip",
            ))
        fig.add_trace(go.Scatter(
            x=order["coverage_pct"], y=order["short"], mode="markers", name="Coverage",
            marker=dict(color=order["color"], size=15, symbol="diamond-open", line=dict(width=2)),
            customdata=order["label"], hovertemplate="%{customdata}<br>Coverage %{x:.1f}%<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=order["recall_10_pct"], y=order["short"], mode="markers", name="Recall",
            marker=dict(color=order["color"], size=8, symbol="circle", line=dict(color=ui.SURFACE, width=1)),
            customdata=order["label"], hovertemplate="%{customdata}<br>Recall %{x:.1f}%<extra></extra>",
        ))
        ui.base_layout(fig, height=400)
        fig.update_xaxes(range=[0, 105], ticksuffix="%")
        fig.update_yaxes(showgrid=False)
        tv1 = head.set_index("method_id").loc["tracking_v1"]
        wasb = head[head["family"] == "WASB"]
        gap = (wasb["coverage_pct"] - wasb["recall_10_pct"]).abs().max()
        ui.show_chart(fig, "research_coverage_recall", alt=(
            f"Tracking V1 covers {tv1['coverage_pct']:.0f}% of frames but recalls only {tv1['recall_10_pct']:.0f}% of balls; "
            f"for the WASB detectors coverage and recall differ by at most {gap:.1f} points."))
        st.caption("A large gap means many predictions are wrong. The denominators differ: "
                   f"{pool_counts['frames']} frames for coverage, {pool_counts['visible']} visible frames for recall.")

    ui.section("Precision–recall", "Each labelled point is one method on the pool; faint lines join one detector's confidence thresholds. The right panel zooms into the high-precision region.")
    _pr_scatter(ui, data, head)

    left, right = st.columns([1.3, 1])
    with left:
        ui.section("Localization error", "RMSE and maximum error in image pixels (log scale), not physical distance")
        fig = make_subplots(rows=1, cols=2, shared_yaxes=True, subplot_titles=["RMSE (px)", "Maximum error (px)"],
                            horizontal_spacing=0.05)
        for col, column in ((1, "rmse_px"), (2, "max_error_px")):
            fig.add_trace(go.Bar(
                y=head["short"], x=head[column], orientation="h", marker=dict(color=head["color"], cornerradius=3),
                text=[f"{v:.1f}" for v in head[column]], textposition="outside", textfont=dict(color=ui.TEXT, size=10),
                cliponaxis=False, showlegend=False, customdata=head["label"],
                hovertemplate="%{customdata}<br>%{x:.2f} px<extra></extra>",
            ), row=1, col=col)
            ticks = log_ticks(head[column], axis_min=2, steps=(1,))
            fig.update_xaxes(type="log", range=[np.log10(2), np.log10(max(head[column].max() * 4, 10))],
                             tickvals=ticks, ticktext=[f"{t:g}" for t in ticks], row=1, col=col)
        ui.base_layout(fig, height=380)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_annotations(font=dict(size=12, color=ui.TEXT_MUTED))
        fig.update_layout(margin=dict(l=10, r=40, t=48, b=36))
        worst = head.loc[head["rmse_px"].idxmax()]
        under = int((head["rmse_px"] < 10).sum())
        ui.show_chart(fig, "research_errors", alt=(
            f"{under} of {len(head)} methods have an RMSE under 10 px; {worst['short']} reaches {worst['rmse_px']:.0f} px "
            f"RMSE and {worst['max_error_px']:.0f} px maximum error because of gross false detections."))
    with right:
        ui.section("Median and 95th-percentile error", "WASB detectors only · the Phase 13.8 metrics are the only output that reports them")
        p138 = data.tables["phase13_8_metrics.csv"]
        loc = p138[(p138["scope"] == "newer_rallies_pooled") & (p138["stage"] == "final")][
            ["detector_id", "rmse_px", "median_error_px", "p95_error_px", "max_error_px"]].copy()
        names = {"maximum_050": "WASB max 0.50", "maximum_030": "WASB max 0.30", "original_030": "WASB 0.30"}
        loc["detector_id"] = loc["detector_id"].map(lambda d: names.get(d, d))
        st.dataframe(loc.rename(columns={"detector_id": "Detector", "rmse_px": "RMSE (px)", "median_error_px": "Median (px)",
                                         "p95_error_px": "P95 (px)", "max_error_px": "Max (px)"}),
                     hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ("RMSE (px)", "Median (px)", "P95 (px)", "Max (px)")},
                     alt="Median, 95th-percentile and maximum pixel error for the WASB detectors from Phase 13.8.")
        st.caption("RMSE pools every visible prediction, so a few gross false positives dominate it. Pixel errors are "
                   "image-plane errors, not distances on court. No evaluation output reports MAE, so none is shown.")

    ui.section("Confidence thresholds", "Same pool and evaluator at each detector threshold. Lower thresholds find more balls but admit gross false detections.")
    sweeps = rd.threshold_sweeps(data)
    fig = make_subplots(rows=1, cols=3, subplot_titles=["Confirmed precision @10 px", "Recall @10 px", "RMSE (px, log scale)"],
                        horizontal_spacing=0.07)
    for sweep, grp in sweeps.groupby("sweep"):
        style = SWEEP_STYLE.get(sweep, dict(color=ui.TEXT_MUTED, dash="solid", symbol="circle"))
        for col, column in ((1, "confirmed_precision_10_pct"), (2, "recall_10_pct"), (3, "rmse_px")):
            fig.add_trace(go.Scatter(
                x=grp["threshold"], y=grp[column], mode="lines+markers", name=sweep, legendgroup=sweep,
                showlegend=col == 1, line=dict(color=style["color"], dash=style["dash"], width=2),
                marker=dict(symbol=style["symbol"], size=9, color=style["color"], line=dict(width=1.5, color=style["color"])),
                hovertemplate=sweep + "<br>threshold %{x:.2f}<br>%{y:.2f}<extra></extra>",
            ), row=1, col=col)
    ticks = log_ticks(sweeps["rmse_px"], axis_min=2)
    ui.base_layout(fig, height=340)
    fig.update_xaxes(title="confidence threshold", tickvals=sorted(sweeps["threshold"].unique()))
    fig.update_yaxes(ticksuffix="%", row=1, col=1)
    fig.update_yaxes(ticksuffix="%", row=1, col=2)
    fig.update_yaxes(type="log", tickvals=ticks, ticktext=[f"{t:g}" for t in ticks], row=1, col=3)
    fig.update_annotations(font=dict(size=12, color=ui.TEXT_MUTED))
    fig.update_layout(margin=dict(t=80), legend=dict(y=1.22))
    low = sweeps[sweeps["threshold"] == sweeps["threshold"].min()]
    high = sweeps[sweeps["threshold"] >= 0.3]
    ui.show_chart(fig, "research_thresholds", alt=(
        f"At the lowest threshold ({sweeps['threshold'].min():.2f}) RMSE rises to "
        f"{low['rmse_px'].min():.0f}–{low['rmse_px'].max():.0f} px; at thresholds of 0.30 and above every detector's RMSE "
        f"is at most {high['rmse_px'].max():.1f} px."))


def _pr_scatter(ui, data: rd.ResearchData, head: pd.DataFrame) -> None:
    sweeps = rd.threshold_sweeps(data)
    fig = make_subplots(rows=1, cols=2, column_widths=[0.5, 0.5],
                        subplot_titles=["All methods", "High-precision region (zoom)"], horizontal_spacing=0.08)
    zoom_x = [62, 90]
    zoom_y = [95.5, 98.8]
    for col in (1, 2):
        for sweep, grp in sweeps.groupby("sweep"):
            style = SWEEP_STYLE.get(sweep, dict(color=ui.TEXT_MUTED, dash="solid", symbol="circle"))
            fig.add_trace(go.Scatter(
                x=grp["recall_10_pct"], y=grp["confirmed_precision_10_pct"], mode="lines+markers",
                line=dict(color=ui.hex_to_rgba(style["color"], 0.45), dash=style["dash"], width=1.5),
                marker=dict(size=5, color=ui.hex_to_rgba(style["color"], 0.6)),
                name=f"{sweep} thresholds", legendgroup=sweep, showlegend=False,
                customdata=np.stack([grp["threshold"], grp["rmse_px"]], axis=-1),
                hovertemplate=sweep + " @ %{customdata[0]:.2f}<br>recall %{x:.1f}% · precision %{y:.1f}%"
                              "<br>RMSE %{customdata[1]:.1f} px<extra></extra>",
            ), row=1, col=col)
        fig.add_trace(go.Scatter(
            x=head["recall_10_pct"], y=head["confirmed_precision_10_pct"], mode="markers",
            marker=dict(color=head["color"], size=12, line=dict(color=ui.SURFACE, width=1.5)), showlegend=False,
            customdata=np.stack([head["label"], head["coverage_pct"], head["rmse_px"], head["false_predictions_10"],
                                 head["f1_10_pct"]], axis=-1),
            hovertemplate="%{customdata[0]}<br>confirmed precision %{y:.2f}% · recall %{x:.2f}%"
                          "<br>F1 %{customdata[4]:.1f}% · coverage %{customdata[1]:.1f}%"
                          "<br>RMSE %{customdata[2]:.2f} px · false predictions %{customdata[3]}<extra></extra>",
        ), row=1, col=col)
    for _, r in head.iterrows():
        position = FULL_LABELS.get(r["method_id"])
        if position:  # isolated points are labelled in the full panel; the cluster is labelled in the zoom
            fig.add_trace(go.Scatter(x=[r["recall_10_pct"]], y=[r["confirmed_precision_10_pct"]], mode="text",
                                     text=[r["short"]], textposition=position, textfont=dict(color=ui.TEXT, size=11),
                                     showlegend=False, hoverinfo="skip"), row=1, col=1)
        in_zoom = zoom_x[0] <= r["recall_10_pct"] <= zoom_x[1] and zoom_y[0] <= r["confirmed_precision_10_pct"] <= zoom_y[1]
        if in_zoom:
            ax, ay = ZOOM_CALLOUTS.get(r["method_id"], (0, -24))
            fig.add_annotation(x=r["recall_10_pct"], y=r["confirmed_precision_10_pct"], text=r["short"], showarrow=True,
                               arrowhead=0, arrowwidth=1, arrowcolor=ui.TEXT_MUTED, ax=ax, ay=ay,
                               font=dict(size=10, color=ui.TEXT), row=1, col=2)
    cluster = head[head["recall_10_pct"].between(*zoom_x) & head["confirmed_precision_10_pct"].between(*zoom_y)]
    if not cluster.empty:
        fig.add_shape(type="rect", x0=zoom_x[0], x1=zoom_x[1], y0=zoom_y[0], y1=zoom_y[1],
                      line=dict(color=ui.TEXT_MUTED, width=1, dash="dot"), row=1, col=1)
        fig.add_annotation(x=zoom_x[0], y=zoom_y[0], text="zoomed →", showarrow=False, xanchor="left", yanchor="top",
                           font=dict(size=10, color=ui.TEXT_MUTED), row=1, col=1)
    for family, color in FAMILY_COLORS.items():
        if family in set(head["family"]):
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=family, marker=dict(color=color, size=10)),
                          row=1, col=1)
    ui.base_layout(fig, height=440)
    fig.update_xaxes(title="recall @10 px (%)", range=[0, 100], row=1, col=1)
    fig.update_yaxes(title="confirmed precision @10 px (%)", range=[40, 103], row=1, col=1)
    fig.update_xaxes(title="recall @10 px (%)", range=zoom_x, row=1, col=2)
    fig.update_yaxes(range=zoom_y, row=1, col=2)
    fig.update_annotations(selector=dict(xref="paper"), font=dict(size=12, color=ui.TEXT_MUTED))
    fig.update_layout(margin=dict(t=48, b=96), legend=dict(orientation="h", y=-0.22, yanchor="top", x=0))
    best = head.loc[head["f1_10_pct"].idxmax()]
    worst = head.loc[head["confirmed_precision_10_pct"].idxmin()]
    ui.show_chart(fig, "research_pr_scatter", alt=(
        f"WASB detectors combine high precision with the highest recall; {best['short']} has the best F1 "
        f"({best['f1_10_pct']:.1f}%). {worst['short']} sits far below at {worst['confirmed_precision_10_pct']:.1f}% "
        "confirmed precision."))


# ---------------------------------------------------------------------------
# Generalization and overfitting
# ---------------------------------------------------------------------------


def _generalization(ui, data: rd.ResearchData) -> None:
    f = data.manifest["findings"]
    gen = rd.generalization(data)
    gen["scope_label"] = gen["scope"].map(SCOPE_LABELS)
    ui.section("Generalization and overfitting",
               "Tracking V1 on the development rally it was tuned on, then on the two later diagnostic rallies. The original ETL is shown for reference.")
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Confirmed precision @10 px", "Recall @10 px"],
                        horizontal_spacing=0.08)
    for method_id, family in (("tracking_v1", "Tracking V1"), ("original_etl", "Original pipeline")):
        sub = gen[gen["method_id"] == method_id]
        for col, column in ((1, "confirmed_precision_10_pct"), (2, "recall_10_pct")):
            fig.add_trace(go.Bar(
                x=sub["scope_label"], y=sub[column], name=short_label(sub["label"].iloc[0]),
                legendgroup=method_id, showlegend=col == 1,
                marker=dict(color=FAMILY_COLORS[family], cornerradius=3),
                text=[f"{v:.0f}" for v in sub[column]], textposition="outside",
                textfont=dict(color=ui.TEXT_MUTED, size=10), cliponaxis=False,
                hovertemplate=f"{short_label(sub['label'].iloc[0])}" + "<br>%{x}: %{y:.2f}%<extra></extra>",
            ), row=1, col=col)
    ui.base_layout(fig, height=360, barmode="group")
    fig.update_yaxes(range=[0, 112], ticksuffix="%")
    fig.update_annotations(font=dict(size=12, color=ui.TEXT_MUTED))
    fig.update_layout(bargap=0.3, margin=dict(t=72), legend=dict(y=1.18))
    tv1 = gen[gen["method_id"] == "tracking_v1"].set_index("scope")
    etl_floor = gen[gen["method_id"] == "original_etl"]["confirmed_precision_10_pct"].min()
    ui.show_chart(fig, "research_generalization", alt=(
        f"Tracking V1 precision falls from {tv1.loc[rd.DEV_SCOPE, 'confirmed_precision_10_pct']:.0f}% on the development "
        f"rally to {tv1.loc['independent_001', 'confirmed_precision_10_pct']:.0f}% on diagnostic rally 1, while the original "
        f"ETL stays at or above {etl_floor:.1f}% on every rally."))
    table = gen.assign(Method=gen["label"].map(short_label), Scope=gen["scope_label"])[
        ["Method", "Scope", "frames", "predictions", "correct_10", "false_10", "confirmed_precision_10_pct",
         "recall_10_pct", "rmse_px", "max_error_px"]]
    st.dataframe(
        table.rename(columns={"frames": "Frames", "predictions": "Predictions", "correct_10": "Correct", "false_10": "False",
                              "confirmed_precision_10_pct": "Confirmed precision", "recall_10_pct": "Recall",
                              "rmse_px": "RMSE (px)", "max_error_px": "Max error (px)"}),
        hide_index=True, width="stretch",
        column_config={"Confirmed precision": st.column_config.NumberColumn(format="%.1f%%"),
                       "Recall": st.column_config.NumberColumn(format="%.1f%%"),
                       "RMSE (px)": st.column_config.NumberColumn(format="%.1f"),
                       "Max error (px)": st.column_config.NumberColumn(format="%.1f")},
        alt="Tracking V1 and original ETL accuracy on each research rally.",
    )
    st.caption("On the development rally confirmed precision equals precision, because it has no frames annotated as not visible.")

    c = f["clusters"]
    a = f["anchors"]
    r = f["temporal_recoveries"]
    both = r["by_anchor_pair"].get("both_correct", {})
    two_bad = r["by_anchor_pair"].get("two_incorrect", {})
    share = 100 * c["tracking_v1_false_near_clusters"] / c["tracking_v1_false_total"]["combined"]
    col1, col2 = st.columns(2)
    with col1:
        ui.card(
            "<b>What changed.</b> Tracking V1 was built and tuned on the development rally, where it scored "
            f"{tv1.loc[rd.DEV_SCOPE, 'confirmed_precision_10_pct']:.1f}% precision with "
            f"{ui.fmt_int(tv1.loc[rd.DEV_SCOPE, 'false_10'])} false predictions. On diagnostic rally 1 precision fell to "
            f"{tv1.loc['independent_001', 'confirmed_precision_10_pct']:.1f}% with "
            f"{ui.fmt_int(tv1.loc['independent_001', 'false_10'])} false predictions, and on rally 2 it was "
            f"{tv1.loc['independent_002', 'confirmed_precision_10_pct']:.1f}%. Pooled, it reached "
            f"{tv1.loc[rd.POOL_SCOPE, 'confirmed_precision_10_pct']:.1f}% precision, "
            f"{ui.fmt_int(tv1.loc[rd.POOL_SCOPE, 'false_10'])} false predictions and an RMSE of "
            f"{tv1.loc[rd.POOL_SCOPE, 'rmse_px']:.0f} px.<br><br>"
            "<b>Persistent false-candidate clusters.</b> The research found "
            f"{c['total']} clusters of repeated false detections at fixed image positions "
            f"({', '.join(f'{n} in {SCOPE_LABELS[k].lower()}' for k, n in sorted(c['by_rally'].items()))}). "
            f"{c['tracking_v1_false_near_clusters']} of Tracking V1's {c['tracking_v1_false_total']['combined']} false "
            f"predictions ({share:.1f}%) sat near one. In rally 1 the dominant cluster produced false candidates in "
            f"{c['dominant_cluster_false_frames']['independent_001']} frames and "
            f"{c['tracking_v1_false_near_clusters_by_rally']['independent_001']} false predictions; the research notes "
            "it as a white baseline center mark on visual inspection.",
            kind="warn",
        )
    with col2:
        tv1_decision = next(d for d in data.manifest["decisions"] if d["subject"] == "Tracking V1")
        ui.card(
            "<b>Why errors compounded.</b> Tracking V1 fills gaps from motion anchors. "
            f"{a['incorrect']} of its {a['total']} anchors were wrong. Recoveries between two correct anchors were "
            f"correct {both.get('accepted_correct', 0)} of {sum(both.values())} times, and recoveries between two wrong "
            f"anchors were wrong {two_bad.get('accepted_incorrect', 0)} of {sum(two_bad.values())} times, so "
            "reconstruction could not repair systematically wrong observations.<br><br>"
            f"<b>Decision.</b> {tv1_decision['decision']} (formal: <code>{tv1_decision['source'].split('/')[-1]}</code>, "
            f"\"{tv1_decision['quote']}\").",
            kind="info",
        )
    ui.card(
        f"<b>Why the {data.manifest['pool']['frames']}-frame pool is no longer independent validation.</b> The two "
        "diagnostic rallies were first held out as independent validation. They were then used to diagnose Tracking V1 "
        "and to choose detectors, thresholds and fusion rules (Phases 12.8 to 13.8), so every later result on them is "
        "in-sample. The research policy states that once annotated rallies guide development they become diagnostic "
        "data, and that new validation needs fresh, untouched footage. Both clips also appear to come from the same "
        "match, and whether they overlap the detectors' training data is unknown.",
        kind="warn",
    )


# ---------------------------------------------------------------------------
# Trajectory reconstruction
# ---------------------------------------------------------------------------


def _reconstruction(ui, data: rd.ResearchData) -> None:
    recon = data.tables["reconstruction.csv"].copy()
    recon["scope_label"] = recon["scope"].map(SCOPE_LABELS)
    recon["row"] = recon["label"].str.replace("Guarded reconstruction on ", "Guarded · ", regex=False) + " · " + recon["scope_label"]
    ui.section("Trajectory reconstruction",
               f"Positions each method added to its input, and how many were correct within {rd.TOLERANCE_PX} px. Counts are derived from aggregate evaluation totals.")
    fig = go.Figure()
    colors = recon["family"].map(FAMILY_COLORS)
    fig.add_trace(go.Bar(y=recon["row"], x=recon["correct_added"], orientation="h", name="Correct",
                         marker=dict(color=colors), hovertemplate="%{y}<br>correct %{x}<extra></extra>"))
    fig.add_trace(go.Bar(y=recon["row"], x=recon["incorrect_added"], orientation="h", name="Wrong (hatched)",
                         marker=dict(color=colors, pattern=HATCH), hovertemplate="%{y}<br>wrong %{x}<extra></extra>"))
    fig.add_trace(go.Bar(y=recon["row"], x=recon["uncertain_added"], orientation="h", name="On uncertain frames",
                         marker=dict(color="#4A5873"), hovertemplate="%{y}<br>uncertain %{x}<extra></extra>"))
    for _, r in recon.iterrows():
        text = (f"+{r['positions_added']}: {r['correct_added']} correct, {r['incorrect_added']} wrong"
                + (f", {r['uncertain_added']} uncertain" if r["uncertain_added"] else "")
                if r["positions_added"] else "0 positions added")
        fig.add_annotation(x=max(r["positions_added"], 0), y=r["row"], text=text, showarrow=False, xanchor="left",
                           xshift=6, font=dict(size=11, color=ui.TEXT_MUTED))
    ui.base_layout(fig, height=400, barmode="stack")
    fig.update_xaxes(title="positions added", range=[0, max(recon["positions_added"].max() * 1.45, 5)])
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_layout(margin=dict(l=10, r=20, t=48, b=40))
    zero = recon[recon["method_id"] == "guarded_wasb_reconstruction"]
    parts = [f"{r['label']} ({SCOPE_LABELS.get(r['scope'], r['scope']).lower()}): +{r['positions_added']}, "
             f"{r['correct_added']} correct" for _, r in recon[recon["method_id"] != "guarded_wasb_reconstruction"].iterrows()]
    ui.show_chart(fig, "research_reconstruction", alt=(
        "; ".join(parts) + f"; guarded WASB reconstruction: {int(zero['positions_added'].sum())} positions added."))
    table = recon[["label", "scope_label", "base", "positions_added", "correct_added", "incorrect_added",
                   "uncertain_added", "observations_rejected", "rejected_correct"]].rename(columns={
        "label": "Method", "scope_label": "Scope", "base": "Input", "positions_added": "Added",
        "correct_added": "Correct", "incorrect_added": "Wrong", "uncertain_added": "Uncertain",
        "observations_rejected": "Rejected first", "rejected_correct": "…of which correct"})
    st.dataframe(table, hide_index=True, width="stretch",
                 alt="Positions added and observations rejected by each reconstruction method.")
    st.caption("\"Rejected first\" counts observations a method's preprocessing removed before reconstructing. "
               "\"…of which correct\" counts how many of those removed observations had been correct.")

    decisions = data.tables["phase13_8_decisions.csv"]
    policy = data.manifest["acceptance_policy"]
    added = int(zero["positions_added"].sum())
    headline = "added zero positions" if added == 0 else f"added {added} positions"
    ui.card(
        f"<b>The guarded WASB reconstruction {headline} and was not promoted.</b> Phase 13.8 ran it on all "
        f"three WASB detectors. Across the scopes shown it placed {added} positions"
        + (", so there was no reconstruction accuracy to measure. " if added == 0 else ". ")
        + "Its preprocessing removed "
        f"{int(zero['observations_rejected'].min())}–{int(zero['observations_rejected'].max())} observations per detector, all "
        "of them confirmed false. Every detector passed the safety gates, but none met strict eligibility "
        f"({int((~decisions['preprocessing_eligible_strict'].astype(bool)).sum())} of {len(decisions)} not strictly eligible), "
        "which requires a measurable improvement on each rally as well as pooled. The configured fallback is "
        f"\"{policy['fallback_if_no_improvement'].replace('_', ' ')}\".",
        kind="warn",
    )
    tv1_dev = recon[(recon["method_id"] == "tracking_v1_reconstruction") & (recon["scope"] == rd.DEV_SCOPE)].iloc[0]
    tv1_pool = recon[(recon["method_id"] == "tracking_v1_reconstruction") & (recon["scope"] == rd.POOL_SCOPE)].iloc[0]
    ui.card(
        f"<b>No further claims.</b> Tracking V1's hybrid reconstruction added {tv1_dev['correct_added']} correct and "
        f"{tv1_dev['incorrect_added']} wrong positions on the rally it was tuned on, but {tv1_pool['correct_added']} correct "
        f"and {tv1_pool['incorrect_added']} wrong positions on the diagnostic pool. The research code also contains "
        "Kalman, spline and physics-based reconstruction modules. None of them has a comparable evaluation in these "
        "results, so this page makes no claim that any of them improved tracking.",
        kind="info",
    )


# ---------------------------------------------------------------------------
# Research decisions
# ---------------------------------------------------------------------------


def _decisions(ui, data: rd.ResearchData) -> None:
    ui.section("Research decisions",
               "Formal decisions quote a decision document. Inferred decisions come from evaluation output files that have no decision document.")
    def basis(d: dict) -> str:
        return ":green-badge[Formal decision]" if d["basis"] == "formal" else ":gray-badge[Inferred from outputs]"

    rows = pd.DataFrame([{
        "Subject": f"**{d['subject']}**", "Decision": d["decision"], "Basis": basis(d),
        "Evidence": d["evidence"],
        "Source": f"`{d['source'].split('/')[-1]}`" + (f" · *“{d['quote']}”*" if d["quote"] else ""),
    } for d in data.manifest["decisions"]])
    st.table(rows.set_index("Subject"), alt="Research decisions with their basis, supporting evidence and source document.")
    acc = data.tables["phase13_8_acceptance.csv"].copy()
    with st.expander("Phase 13.8 acceptance checks (per detector and scope)"):
        acc["scope"] = acc["scope"].map(lambda s: SCOPE_LABELS.get(s, s.replace("_", " ")))
        st.dataframe(acc.rename(columns={
            "detector_id": "Detector", "scope": "Scope", "lost_correct": "Lost correct", "new_correct": "New correct",
            "new_false": "New false", "removed_false": "Removed false", "safety_gates_pass": "Safety gates pass",
            "measurable_improvement": "Measurable improvement", "detector_oracle_target_met": "Oracle target met"}),
            hide_index=True, width="stretch",
            alt="Phase 13.8 acceptance checks for each WASB detector and scope.")
        st.caption(data.manifest["acceptance_interpretation"])


# ---------------------------------------------------------------------------
# Methodology and limitations
# ---------------------------------------------------------------------------


def _methodology(ui, data: rd.ResearchData) -> None:
    m = data.manifest
    d = m["metric_definitions"]
    ui.section("Methodology and limitations")
    left, right = st.columns([1, 1])
    with left:
        items = [
            ("Correct", d["correct"]), ("Precision", d["precision"]), ("Confirmed precision", d["confirmed_precision"]),
            ("Recall", d["recall"]), ("Coverage", d["coverage"]), ("RMSE", d["rmse"]), ("Oracle recall", d["oracle_recall"]),
            ("F1", d["f1"]), ("Uncertain frames", d["uncertain"]),
        ]
        ui.card("<b>Metric definitions</b><br>" + "".join(f"<br><b>{k}.</b> {v}" for k, v in items)
                + f"<br><br><span class='cv-muted'>Evaluator note: {d['evaluator']}</span>", kind="info")
    with right:
        total = sum(x["frames"] for x in m["datasets"])
        wasb = next(x for x in m["detectors"] if x["id"] == "wasb")
        ui.card(
            "<b>Limitations</b><br>"
            "<br>• <b>In-sample.</b> Every diagnostic-pool result is in-sample: these rallies guided method and threshold choices."
            f"<br>• <b>Small dataset.</b> {len(m['datasets'])} annotated rallies and {total} annotated frames in total."
            "<br>• <b>Same match.</b> Both diagnostic clips appear to come from one match. Overlap with detector training data is unknown."
            f"<br>• <b>Licensing.</b> Checkpoint use is \"{wasb['checkpoint_usage']}\"; redistribution and commercial rights "
            "are unverified, and TrackNetV2's historical source licensing is unresolved."
            "<br>• <b>Scope of validation.</b> Only 2-D ball detection was evaluated. Player movement accuracy and projected shot-speed "
            "accuracy have never been validated."
            "<br>• <b>Pixels, not meters.</b> Every localization error is in image pixels and is not a physical distance."
            "<br>• <b>No MAE.</b> No evaluation reports mean absolute error, so none is shown."
            "<br>• <b>Offline.</b> The evaluated pipelines ran offline on CPU. No real-time performance is claimed.",
            kind="warn",
        )
    with st.expander("Research data provenance"):
        st.caption(f"Imported {m['imported_utc']} by {m['importer']} from {m['source_root']} (read-only).")
        for check in data.checks:
            icon = ":material/check_circle:" if check.passed else ":material/error:"
            st.markdown(f"{icon} **{check.name}** · {check.detail}")
        sources = pd.DataFrame(m["sources"])[["path", "verification", "sha256"]]
        sources["sha256"] = sources["sha256"].str[:12] + "…"
        st.dataframe(sources.rename(columns={"path": "Source file", "verification": "Recorded-hash check", "sha256": "SHA-256"}),
                     hide_index=True, width="stretch", alt="Research source files with their checksum verification status.")
        st.caption("Excluded from the import: " + "; ".join(m["excluded"]) + ".")
