"""Shared selection UI; ETL and research clips never share analytics loaders."""
import os
import re
from pathlib import Path
from urllib.parse import quote

import streamlit as st
import match_registry as mr


def catalog(specs, local_dir):
    """Combine registry entries and legacy/custom ETL datasets.

    An absent private registry is normal in public deployments. Invalid registry
    contents produce a warning rather than implicitly selecting another rally.
    """
    problems = []
    try:
        clips = mr.load_registry(Path(local_dir) / "match_registry.json")
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        problems.append(f"Match registry could not be loaded: {exc}")
        clips = {"synthetic": mr.synthetic_clip()}

    available = {spec.id: spec for spec in specs}
    for cid, clip in list(clips.items()):
        if clip.kind != "research" and clip.dataset_id not in available:
            problems.append(f"Registered ETL dataset {cid!r} is unavailable.")
            del clips[cid]

    represented = {clip.dataset_id for clip in clips.values() if clip.dataset_id}
    for spec in specs:
        if spec.id in represented:
            continue
        if spec.id in clips:
            problems.append(f"ETL dataset ID {spec.id!r} collides with a registry clip.")
            continue
        if spec.id == "synthetic":
            clips[spec.id] = mr.synthetic_clip()
            continue
        replay = None
        if spec.id == "original":
            candidate = spec.data_dir / "vienna_replay.mp4"
            if candidate.is_file():
                try:
                    replay = candidate.resolve().relative_to(
                        Path(__file__).resolve().parents[1]
                    ).as_posix()
                except ValueError:
                    pass
        clips[spec.id] = mr.Clip(
            id=spec.id, match_id=f"etl:{spec.id}", match_name=spec.label,
            tournament=None, rally=1, players=("Player 1", "Player 2"),
            kind="baseline", private=True, dataset_id=spec.id,
            replay=replay, movement=None, identity_mapping={},
            identity_verified=False,
        )
    return clips, problems


def choose_clip(clips):
    """Select one registry clip. Preserve legacy ?dataset= links and state."""
    matches = mr.match_ids(clips)
    default_clip = next((cid for cid, c in clips.items()
                         if c.kind == "research" and c.replay), None)
    if default_clip is None:
        default_clip = "synthetic" if "synthetic" in clips else next(iter(clips))
    requested = st.session_state.get("dataset")
    if requested not in clips:
        requested = str(st.query_params.get("dataset", default_clip))
    if requested not in clips:
        requested = default_clip
    initial = clips[requested]

    def match_label(mid):
        first = mr.rallies_for_match(clips, mid)[0]
        return (f"{first.tournament} — {first.match_name}"
                if first.tournament else first.match_name)

    if st.session_state.get("cv_match") not in matches:
        st.session_state["cv_match"] = initial.match_id
    mid = st.selectbox("Match", matches, format_func=match_label, key="cv_match")
    rallies = mr.rallies_for_match(clips, mid)
    options = [c.id for c in rallies]
    if st.session_state.get("cv_rally") not in options:
        st.session_state["cv_rally"] = mr.select_clip(clips, mid, requested).id
    cid = st.selectbox(
        "Rally", options, format_func=lambda value: clips[value].rally_label,
        key="cv_rally",
    )
    clip = clips[cid]
    st.session_state["dataset"] = cid
    if st.query_params.get("dataset") != cid:
        st.query_params["dataset"] = cid
    if clip.private and not clip.identity_verified:
        st.caption("Registered match metadata; player assignments are unverified.")
    return clip


def unified_replay_path(clip, root=None):
    """Resolve an optional local presentation derivative, never the data source."""
    if clip.kind != "research" or not clip.private or not clip.replay:
        return None
    if not re.fullmatch(r"[A-Za-z0-9_-]+", clip.id):
        return None
    try:
        relative = Path(mr.relative_path(clip.replay))
        if relative.suffix.lower() != ".html":
            return None
        root = Path(root or os.environ.get(
            "COURTVISION_RESEARCH_ROOT", Path.home() / "Downloads"
        )).resolve()
        derived = relative.with_name(f"courtvision_replay_18_2_4_{clip.id}.html")
        candidate = root / derived
        if (candidate.is_symlink() or not candidate.resolve().is_relative_to(root)
                or not candidate.is_file()):
            return None
        return derived.as_posix()
    except (OSError, ValueError, TypeError, RuntimeError):
        return None


from replay_urls import browser_replay_url


def render_research_clip(clip, page):
    """Render research clip context without entering the ETL loading path."""
    st.title(page)
    st.subheader(f"{clip.match_name} · {clip.rally_label}")
    st.caption(f"Research clip: {clip.id} · Private local data · Experimental tracking")
    st.caption('Footage credits — US Open, Wimbledon and Roland Garros broadcast footage: all rights remain with the respective copyright and broadcast rights holders. Veritone and IMG are the reported footage permission providers. Harrison Savko, the developer of CourtVision, does not own or claim copyright over the original broadcast footage. Private research preview; external distribution is not approved.')
    if not clip.identity_verified:
        st.caption("Player assignments are not verified; use Near/Far labels.")
    if page in {"Rally Replay", "Replay Dashboard"}:
        if clip.replay:
            unified = unified_replay_path(clip)
            replay_url = browser_replay_url(unified or clip.replay)
            st.caption(f"[Open standalone replay]({replay_url}) · Use the standalone view for unrestricted vertical scrolling.")
            st.iframe(
                replay_url, height=1500 if unified else 1050,
            )
            if unified:
                st.caption("Unified replay · Live analytics use the renderer's confirmed video frame. Local replay server required; no new inference is performed.")
            else:
                st.caption("Existing research renderer; no new inference is performed.")
                st.caption("Unified analytics copy unavailable locally; showing the original replay.")
        else:
            st.warning("No replay is registered for this rally.")
        if page == "Replay Dashboard":
            st.divider()
            st.header("Rally analytics")
            active = st.radio(
                "Analytics section",
                ["Match Overview", "Player Analytics", "Shot Analytics", "Data Quality"],
                horizontal=True, key="cv_research_analytics",
            )
            if active == "Shot Analytics":
                from research_ball_ui import render
                render(clip)
            else:
                from research_movement_ui import render
                render(clip, active)
    elif page in {"Match Overview", "Player Analytics", "Data Quality"}:
        from research_movement_ui import render
        render(clip, page)
    elif page == "Shot Analytics":
        from research_ball_ui import render
        render(clip)
    else:
        st.info("Rally-specific analytics are not integrated for this page.")
    st.caption("ETL statistics from other rallies are not used on this page.")


def render_etl_replay(clip, repo_root, tracking_charts):
    """Keep legacy chart mode; only replay the globally selected ETL clip."""
    mode = st.radio(
        "Replay mode", ["Video replay", "Tracking charts"],
        index=0 if clip.replay else 1, horizontal=True, key="replay_mode",
    )
    if mode == "Tracking charts":
        tracking_charts()
        return
    if not clip.replay:
        st.info("No video is registered for this dataset. Select Tracking charts for analytics.")
        return
    root = Path(repo_root).resolve()
    video = (root / clip.replay).resolve()
    if not video.is_relative_to(root) or not video.is_file():
        st.warning("The selected replay video was not found inside the portfolio repository.")
        return
    st.video(str(video))
    st.caption("Original computer vision tracking pipeline · Selected rally")
