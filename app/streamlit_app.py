import streamlit as st
import compare_tab
import info_panels
from ui import theme, intro, detector
from spamdetect.config import FINAL_BUNDLE_PATH
from spamdetect.explain.token_evidence import explain_message
from spamdetect.models.model_io import load_bundle


@st.cache_resource
def get_bundle():
    return load_bundle(FINAL_BUNDLE_PATH)


def main():
    st.set_page_config(page_title="SpamSense | SMS intelligence", page_icon="🛡️", layout="wide")
    st.session_state.setdefault("ff_light_theme", True)
    light_theme = st.session_state.get("ff_theme_toggle", st.session_state["ff_light_theme"])
    theme.apply(light_theme)
    with st.container(border=True):
        appbar_left, appbar_right = st.columns([5, 1])
        with appbar_left:
            st.markdown('<div class="ff-appbar"><span>SpamSense</span><small>SMS intelligence</small></div>', unsafe_allow_html=True)
        with appbar_right:
            light_theme = st.toggle("Light mode", value=st.session_state["ff_light_theme"], key="ff_theme_toggle")
            st.session_state["ff_light_theme"] = light_theme
    st.session_state.setdefault("ff_stage", "app")
    with st.sidebar:
        theme.brand()
        st.markdown('<div class="ff-nav-label">WORKSPACE</div>', unsafe_allow_html=True)
        page = st.session_state.setdefault("ff_page", "Detector")
        for destination, icon in [("Detector", "◈"), ("Model insights", "▥"), ("Safety", "◇"), ("About", "◎")]:
            if st.button(f"{icon}   {destination}", key=f"nav_{destination}", type="primary" if page == destination else "secondary", use_container_width=True):
                st.session_state["ff_page"] = destination
                st.rerun()
        st.divider()
        st.caption("CS-344L · Group 12\n\nEducational AI demonstration")
    if page == "Detector":
        detector.render(get_bundle, explain_message)
    elif page == "Model insights":
        compare_tab.render()
    elif page == "Safety":
        info_panels.render_safety()
    else:
        info_panels.render_about()
    st.divider()
    st.caption("SpamSense · Academic SMS Spam Detection System · Predictions are decision support, not guaranteed protection.")


if __name__ == "__main__":
    main()
