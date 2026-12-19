from pathlib import Path
import streamlit as st
import streamlit.components.v1 as components

_intro = components.declare_component("spamsense_intro", path=str(Path(__file__).resolve().parents[1] / "components" / "intro"))


def render(stage):
    event = _intro(stage=stage, key=f"ff_intro_{stage}", default=None)
    if event == "continue" or st.button("Skip introduction" if stage == "splash" else "Open detector", type="primary", key=f"ff_skip_{stage}"):
        st.session_state["ff_stage"] = "onboarding" if stage == "splash" else "app"
        st.rerun()
