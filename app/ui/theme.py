from pathlib import Path
import base64
import streamlit as st

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def apply(light: bool = True):
    css = (ASSETS / "styles.css").read_text(encoding="utf-8")
    if light:
        css += (ASSETS / "light.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def brand():
    logo = base64.b64encode((ASSETS / "logo.svg").read_bytes()).decode("ascii")
    st.markdown(f'<div class="ff-brand"><img alt="" src="data:image/svg+xml;base64,{logo}">SpamSense<span>.</span></div>', unsafe_allow_html=True)


def heading(kicker, title, subtitle):
    st.markdown(f'<div class="ff-eyebrow">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(subtitle)
