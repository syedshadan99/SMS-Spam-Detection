import streamlit as st

import compare_tab
import info_panels
import why_panel
from spamdetect.config import ARTIFACTS_DIR
from spamdetect.explain.token_evidence import explain_message
from spamdetect.models.model_io import load_bundle

MODEL_PATH = ARTIFACTS_DIR / "final" / "final_model.joblib"
FALLBACK_MAX_CHARS = 2000
FALLBACK_SAMPLES = [
    ("Spam (Prize Scam)", "Congratulations! Aap ka JazzCash inaam Rs 50000 nikla hai. Claim karne ke liye click karein <URL>"),
    ("Ham (Normal Chat)", "Hey are you coming to the library today? I have the notes for the midterm."),
    ("Tricky Ham (Bank OTP)", "Your OTP for login is 482916. Do not share it with anyone. Valid for 5 minutes."),
]


@st.cache_resource
def get_bundle():
    if not MODEL_PATH.exists():
        return None
    return load_bundle(MODEL_PATH)


def _validate_message(text: str, max_chars: int) -> str | None:
    if hasattr(info_panels, "validate_input"):
        return info_panels.validate_input(text)
    if not text or not text.strip():
        return "Please enter an SMS message before clicking Analyze."
    if len(text) > max_chars:
        return f"Message exceeds the {max_chars}-character limit ({len(text)} characters)."
    return None


def _render_safety_fallback() -> None:
    st.subheader("Safety Notice")
    st.warning(
        "Predictions are for decision support only. Legitimate OTPs, bank alerts, and delivery "
        "notifications can occasionally resemble spam. This app never auto-blocks or deletes messages, "
        "and typed messages are not saved."
    )


def _render_about_fallback() -> None:
    st.subheader("About This System")
    st.write(
        "Group 12 SMS Spam Detection System (CS-344L Artificial Intelligence Lab, Air University Islamabad). "
        "Trained on the anonymised UCI SMS Spam Collection and local Pakistani messages using a from-scratch "
        "Multinomial Naive Bayes model with token-level explanations."
    )


def main() -> None:
    st.set_page_config(page_title="SMS Spam Detector", layout="wide")
    st.title("SMS Spam Detection System")
    st.caption(
        "Decision-support tool only — never auto-blocks messages. Scores are model spam scores, "
        "not guaranteed probabilities."
    )

    tab_detect, tab_compare, tab_info = st.tabs(["Detector", "Compare Experiments", "Safety & About"])

    with tab_detect:
        bundle = get_bundle()
        if bundle is None:
            st.error("Final frozen model not found.")
            st.code(
                "python experiments/freeze_final_model.py\nstreamlit run app/streamlit_app.py",
                language="bash",
            )
        else:
            max_chars = getattr(info_panels, "MAX_INPUT_CHARS", FALLBACK_MAX_CHARS)
            samples = getattr(info_panels, "SAMPLES", FALLBACK_SAMPLES)

            if "sms_input" not in st.session_state:
                st.session_state["sms_input"] = ""

            st.markdown("**Try a sample message (anonymised):**")
            cols = st.columns(len(samples))
            for col, item in zip(cols, samples):
                label, sample_text = item if isinstance(item, tuple) else (str(item)[:24], str(item))
                if col.button(label):
                    st.session_state["sms_input"] = sample_text

            text = st.text_area(
                "Enter an SMS message to check",
                key="sms_input",
                height=130,
                placeholder="Paste or type an SMS message here...",
            )
            st.caption(f"Characters: {len(text)} / {max_chars}")

            if st.button("Analyze", type="primary"):
                err = _validate_message(text, max_chars)
                if err:
                    st.warning(err)
                else:
                    explanation = explain_message(bundle, text, top_k=10)
                    pred_label = str(explanation["label"]).upper()
                    score = float(explanation["spam_probability"])
                    model_name = type(bundle["model"]).__name__
                    cleaner_name = bundle.get("cleaner", "unknown")

                    st.subheader("Result")
                    if pred_label == "SPAM":
                        st.error(f"Prediction: **SPAM**")
                    else:
                        st.success(f"Prediction: **HAM**")
                    st.write(f"Model spam score (not a guaranteed probability): **{score:.4f}**")
                    st.write(f"Model: `{model_name}` | Cleaner: `{cleaner_name}`")

                    why_panel.render(explanation)

    with tab_compare:
        compare_tab.render()

    with tab_info:
        if hasattr(info_panels, "render_safety"):
            info_panels.render_safety()
        else:
            _render_safety_fallback()
        if hasattr(info_panels, "render_about"):
            info_panels.render_about()
        else:
            _render_about_fallback()


if __name__ == "__main__":
    main()
