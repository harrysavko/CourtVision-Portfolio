"""Player-specific movement charts for a selected research rally."""
import streamlit as st
from chart_style import style_chart
from research_movement import MovementError
from research_player_detail import load_detail, figures


def render_detail(clip):
    try:
        data = load_detail(clip)
        if data is None:
            return
        trajectory, heatmaps, distance = figures(data, clip.player_label)
    except MovementError as exc:
        st.warning(f'Per-frame movement charts unavailable: {exc}')
        return
    st.subheader('Court movement')
    st.plotly_chart(style_chart(trajectory), width='stretch', alt='Smoothed player trajectories in court meters; gaps are not connected.')
    st.caption('Only observed, smoothed positions are plotted. Each line stops at missing positions or segment boundaries. Court geometry uses equal meter scaling.')
    st.subheader('Court occupancy')
    for col,side in zip(st.columns(2),('near','far')):
        with col:
            st.plotly_chart(style_chart(heatmaps[side]), width='stretch', alt=f'{clip.player_label(side)} raw court observation heatmap.')
    st.caption('Existing raw eligible sample counts in 1 m bins (partial outer bins). Both panels share a color scale. Counts are not dwell time.')
    st.subheader('Movement over time')
    st.plotly_chart(style_chart(distance), width='stretch', alt='Cumulative observed smoothed player distance in meters over active source time.')
    st.caption(f'Active observation span: {data["active_span"]:.3f} s. This is the first-to-last active timestamp, not a verified point duration. No distance is accumulated across gaps. Speed estimates are intentionally not reported.')
