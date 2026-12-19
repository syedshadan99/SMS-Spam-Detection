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
    theme.apply()
    stage = st.session_state.setdefault("ff_stage", "splash")
    if stage != "app":
        intro.render(stage)
        return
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
        if st.button("View introduction", key="ff_replay"):
            st.session_state["ff_stage"] = "onboarding"
            st.rerun()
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
