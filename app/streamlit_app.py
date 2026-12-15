import streamlit as st

import compare_tab
import info_panels
import why_panel
from spamdetect.config import FINAL_BUNDLE_PATH
from spamdetect.explain.token_evidence import explain_message
from spamdetect.models.model_io import load_bundle


@st.cache_resource
def get_bundle():
    return load_bundle(FINAL_BUNDLE_PATH)


def main() -> None:
    st.set_page_config(page_title="SMS Spam Detector", layout="wide")
    st.title("SMS Spam Detector")
    st.caption("Educational decision support only. Predictions may be wrong; messages are never blocked or stored.")

    detector, compare, safety, about = st.tabs(["Detector", "Compare models", "Safety", "About"])
    with detector:
        st.write("Use an illustrative example or type a message. Avoid entering private information.")
        if "sms_input" not in st.session_state:
            st.session_state["sms_input"] = ""
        cols = st.columns(3)
        for col, sample in zip(cols, info_panels.SAMPLES[:3]):
            if col.button(sample[0], key=f"sample_{sample[0]}"):
                st.session_state["sms_input"] = sample[1]
        cols = st.columns(3)
        for col, sample in zip(cols, info_panels.SAMPLES[3:]):
            if col.button(sample[0], key=f"sample_{sample[0]}"):
                st.session_state["sms_input"] = sample[1]
        text = st.text_area("SMS message", key="sms_input", height=130)
        st.caption(f"Characters: {len(text)} / {info_panels.MAX_INPUT_CHARS}")
        if st.button("Analyze", type="primary"):
            error = info_panels.validate_input(text)
            if error:
                st.warning(error)
            else:
                try:
                    bundle = get_bundle()
                except FileNotFoundError as exc:
                    st.error(str(exc))
                    st.code("python experiments/freeze_final_model.py\nstreamlit run app/streamlit_app.py")
                    return
                explanation = explain_message(bundle, text)
                label = explanation["label"].upper()
                st.subheader(f"Prediction: {label}")
                st.write(f"Model spam score (not a guaranteed probability): **{explanation['spam_probability']:.4f}**")
                st.write(f"Model: `{bundle.get('model_type')}` | Cleaner: `{bundle.get('cleaner')}` | Features: `{bundle.get('features')}`")
                why_panel.render(explanation)
    with compare:
        compare_tab.render()
    with safety:
        info_panels.render_safety()
    with about:
        info_panels.render_about()


if __name__ == "__main__":
    main()
