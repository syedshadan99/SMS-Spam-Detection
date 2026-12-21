from html import escape
import math
import streamlit as st
import info_panels
import why_panel
from ui.theme import heading


def select_sample(text):
    st.session_state["sms_input"] = text
    st.session_state.pop("ff_result", None)


def score_card(explanation, metadata):
    label = str(explanation["label"]).upper()
    score = float(explanation["spam_probability"])
    color = "#FF8B83" if label == "SPAM" else "#86E8B1" if label == "HAM" else "#FFD080"
    ratio = min(1., max(0., score)) if math.isfinite(score) else 0.
    st.markdown(f'''<div class="ff-score"><div class="ff-eyebrow">Model decision</div><h2 style="color:{color}">{escape(label)}</h2><svg viewBox="0 0 220 135" role="img" aria-label="Model spam score {score:.4f}"><path d="M20 110 A90 90 0 0 1 200 110" fill="none" stroke="#46543A" stroke-width="14" stroke-linecap="round"/><path d="M20 110 A90 90 0 0 1 200 110" pathLength="100" stroke="{color}" stroke-dasharray="{ratio*100} 100" fill="none" stroke-width="14"/><text x="110" y="91" fill="#F5F7EF" font-size="28" text-anchor="middle">{score:.4f}</text><text x="110" y="115" fill="#B0BDA3" font-size="11" text-anchor="middle">MODEL SPAM SCORE</text></svg></div>''', unsafe_allow_html=True)
    st.caption("Model spam score, not a guaranteed probability or certainty.")
    for name, value in metadata.items():
        st.text(f"{name}: {value}")


def render(get_bundle, explain_message, get_distilbert_bundle=None, explain_distilbert=None):
    heading("01 / Detector", "Analyze a message", "Inspect an SMS and understand the evidence behind the model's decision.")
    st.session_state.setdefault("sms_input", "")
    model_options = ["Baseline (Naive Bayes)"]
    if get_distilbert_bundle is not None and explain_distilbert is not None:
        model_options.append("DistilBERT (Transformer)")
    left, right = st.columns([1.2, 1])
    with left:
        with st.container(border=True):
            st.subheader("Message workspace")
            st.caption("Avoid entering private information. Choose an illustrative sample or type your own message.")
            selected_model = st.selectbox("Model", model_options, key="ff_model_choice")
            with st.expander("Try an example", expanded=True):
                for group in (info_panels.SAMPLES[:2], info_panels.SAMPLES[2:4], info_panels.SAMPLES[4:]):
                    cols = st.columns(2)
                    for col, (name, sample) in zip(cols, group):
                        col.button(name, key=f"sample_{name}", on_click=select_sample, args=(sample,), use_container_width=True)
            text = st.text_area("SMS message", key="sms_input", height=180, placeholder="Paste or type your message here…")
            st.caption(f"{len(text):,} / {info_panels.MAX_INPUT_CHARS:,} characters")
            st.progress(min(len(text)/info_panels.MAX_INPUT_CHARS, 1.0))
            if st.button("Analyze message", type="primary", use_container_width=True):
                st.session_state.pop("ff_result", None)
                error = info_panels.validate_input(text)
                if error:
                    st.warning(error)
                else:
                    try:
                        with st.spinner("Analyzing message…"):
                            if selected_model == "DistilBERT (Transformer)":
                                bundle = get_distilbert_bundle()
                                explanation = explain_distilbert(bundle, text)
                                meta = {"model_type": "distilbert", "max_length": bundle.get("max_length", 128), "device": "cpu"}
                            else:
                                bundle = get_bundle()
                                explanation = explain_message(bundle, text)
                                meta = {k: bundle.get(k) for k in ("model_type", "cleaner", "features")}
                        st.session_state["ff_result"] = (text, selected_model, explanation, meta)
                    except FileNotFoundError:
                        st.error("The trained model is unavailable. Ask the project maintainer to restore the approved model bundle.")
                    except Exception:
                        st.error("Analysis could not be completed. Ask the project maintainer to check the model and environment.")
    result = st.session_state.get("ff_result")
    if result and (result[0] != text or result[1] != selected_model):
        st.session_state.pop("ff_result", None)
        result = None
    with right:
        with st.container(border=True):
            st.subheader("Classification")
            if result:
                score_card(result[2], result[3])
            else:
                st.markdown('<div class="ff-score"><svg viewBox="0 0 220 135"><path d="M20 110 A90 90 0 0 1 200 110" stroke="#46543A" stroke-width="14" fill="none" stroke-linecap="round"/><text x="110" y="95" text-anchor="middle" font-size="36" fill="#CFFF74">—</text></svg><h3>Awaiting analysis</h3><p>Your model decision will appear here.</p></div>', unsafe_allow_html=True)
    why_panel.render(result[2] if result else None)
