"""Display existing research movement summaries for the selected rally only."""
import streamlit as st
from research_movement import MovementError, load_summary


def render(clip, page):
    if not clip.movement:
        st.warning("No movement dataset is registered for this rally.")
        return
    try:
        data = load_summary(clip)
    except MovementError as exc:
        st.warning(f"Selected rally analytics unavailable: {exc}")
        return
    players = data["players"]
    frames = data["frames"]
    ball = data["ball"]
    if page == "Match Overview":
        a, b, c = st.columns(3)
        a.metric("Active frames", f"{frames:,}")
        b.metric("Ball raw-sample coverage", f"{ball['raw'] / frames:.1%}")
        c.metric("Replay", "Registered" if clip.replay else "Unavailable")
    if page in {"Match Overview", "Player Analytics"}:
        st.subheader("Player movement")
        for col, side in zip(st.columns(2), ("near", "far")):
            p = players[side]
            with col:
                st.markdown(f"**{clip.player_label(side)}**")
                st.metric("Observed smoothed path", f"{p['distance']:.2f} m")
                st.metric("Position coverage", f"{p['coverage']:.1%}")
                st.metric("Supported movement time", f"{p['seconds']:.2f} s")
        st.caption("Distances cover supported observed intervals only. Unsupported gaps are not counted; supported movement time is not the full rally duration.")
        if page == "Player Analytics":
            from research_player_detail_ui import render_detail
            render_detail(clip)
    elif page == "Data Quality":
        st.subheader("Position availability")
        rows = []
        for side in ("near", "far"):
            p = players[side]
            rows.append({"Player": clip.player_label(side), "Active frames": frames,
                         "Assigned": p["assigned"], "Position samples": p["samples"],
                         "Coverage": f"{p['coverage']:.1%}"})
        st.table(rows)
        st.table([{"Player": clip.player_label(side), "Status": status, "Frames": count}
                  for side in ("near", "far") for status, count in players[side]["statuses"].items()])
        st.subheader("Ball tracking availability")
        st.metric("Raw ball samples", f"{ball['raw']:,} / {frames:,}")
        st.metric("Displayable ray samples", f"{ball['rays']:,} / {frames:,}")
        st.table([{"Status": status, "Frames": count} for status, count in ball["statuses"].items()])
    st.caption("Source: existing movement batch manifest; selected movement.json SHA-256 verified. Coverage is availability, not positional accuracy. Experimental research outputs, not production ETL.")
