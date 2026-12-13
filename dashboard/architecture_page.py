"""Dataset-independent system documentation for the CourtVision portfolio."""
from pathlib import Path
import streamlit as st


def render() -> None:
    st.markdown("From tennis footage and reproducible inputs to tracking, data engineering, and interactive analytics.")
    st.image(str(Path(__file__).parent / "assets" / "system_architecture.svg"), width="stretch")
    st.caption("Current architecture: the original ETL analytics and newer research replay paths are separate. This is system documentation, not live pipeline monitoring.")
    st.subheader("How the system works")
    a, b = st.columns(2)
    with a:
        st.markdown("""**01 · Computer vision**

- Detect and associate the two competing players across video frames.
- Detect the ball in image coordinates; the original pipeline uses a YOLO-based detector, while newer research includes WASB.
- Calibrate court coordinates using court keypoints and homography.
- Preserve frame timestamps and detection status for synchronized review.

**02 · Data engineering**

- Extract tracking records, calibration and supplied shot events from JSON.
- Validate metadata and detections, reject outliers and fill eligible short gaps.
- Project player positions to court coordinates, smooth movement and calculate statistics.
- Load four CSV datasets and a data-quality JSON file into persistent storage.""")
    with b:
        st.markdown("""**03 · Infrastructure**

- Docker packages the reproducible ETL code and dependencies.
- GitHub stores source, documentation and tests; GHCR distributes the container image.
- AWS EC2 was used to verify cloud execution of the submitted ETL pipeline, not to host this full application.
- The public synthetic sample keeps the pipeline reproducible without private broadcast media.

**04 · Application and research**

- Streamlit and Plotly display ETL outputs for the synthetic sample and original broadcast rally.
- The separate browser renderer uses video timestamps and previously computed research tracking for six additional clips.
- Model evaluation compares detections with annotations where available; coverage is not accuracy.""")
    st.subheader("Current implementation boundaries")
    st.info("Global match selection, unified video/ETL analytics for every clip, and automatic processing of new uploads are not implemented as a single workflow yet. Broadcast footage and private research data remain local. Court-plane projections are not true airborne ball positions.")
    st.subheader("Reproducible ETL architecture")
    st.caption("The original submission diagram below documents the public synthetic-input workflow in detail.")
