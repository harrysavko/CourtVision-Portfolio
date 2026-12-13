"""Shot and ball analytics for experimental research clips only."""
import streamlit as st
from chart_style import style_chart
import data_layer as dl
from research_ball import BallError, load_ball, figures


def render(clip):
    st.subheader('Ball tracking · experimental')
    try:
        data = load_ball(clip, dl.local_data_dir())
    except BallError as exc:
        st.warning(f'Selected rally ball analytics unavailable: {exc}')
    else:
        a,b,c = st.columns(3)
        a.metric('Active frames',f"{data['frames']:,}")
        b.metric('Raw ball samples',f"{data['observed']:,}")
        c.metric('Raw sample coverage',f"{data['coverage']:.1%}")
        trajectory,timeline = figures(data)
        st.plotly_chart(style_chart(trajectory),width='stretch',alt='Native pixel ball observations, with no lines across missing frames.')
        st.caption('Experimental detector observations in native image pixels, not a physical flight path. Lines stop at missing samples.')
        st.plotly_chart(style_chart(timeline),width='stretch',alt='Availability of raw ball observations by source frame.')
        st.caption('Coverage is availability in the frozen active interval, not detection accuracy or visibility ground truth. Source: selected replay JSON, SHA-256 verified.')
    st.subheader('Shot events')
    a,b,c = st.columns(3)
    a.metric('Shot count','N/A')
    b.metric('Shot speed','N/A')
    c.metric('Shot placement','N/A')
    st.info('No verified shot or bounce event records are established for these research clips. Ball detections are not shot events; airborne image positions are not court landing locations. No speed or player attribution is inferred.')
