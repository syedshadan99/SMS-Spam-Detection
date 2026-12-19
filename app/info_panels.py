import streamlit as st

from spamdetect.config import MAX_INPUT_CHARS

SAMPLES = (
    ("Spam-like English", "You have been selected for a reward. Reply to learn more."),
    ("Spam-like Roman Urdu", "Mubarak ho, inaam hasil karne ke liye foran jawab dein."),
    ("Spam-like mixed", "Urgent offer! Apni details verify karne ke liye reply karein."),
    ("Normal English", "Your class has moved to the main laboratory tomorrow."),
    ("Normal Roman Urdu", "Kal meeting 10 baje hai, please time par aa jana."),
    ("Normal mixed", "Your parcel update is ready; kal receive kar lena."),
)


def validate_input(text: str) -> str | None:
    if not text or not text.strip():
        return "Please type a message."
    if len(text) > MAX_INPUT_CHARS:
        return f"Please keep the message under {MAX_INPUT_CHARS} characters."
    return None


def render_safety() -> None:
    st.title("Awareness comes first.")
    st.caption("Responsible AI / Safety")
    st.info("Model predictions can be wrong. A legitimate bank alert, OTP or delivery message may be classified as spam.")
    st.write("This demonstration does not block or delete messages. Avoid sensitive information. Text is processed by the Streamlit server and held temporarily in session state; this frontend does not persist it to disk.")
    st.write("The displayed score is a model spam score, not guaranteed certainty.")


def render_about() -> None:
    st.title("Intelligence with transparency.")
    st.caption("About SpamSense / Academic research")
    st.write("SMS Spam Detection System — CS-344L Artificial Intelligence Lab, Air University Islamabad, Group 12.")
    st.write("The public corpus is the UCI SMS Spam Collection (dataset 228), by Almeida and Hidalgo, licensed CC BY 4.0: https://doi.org/10.24432/C5CC84.")
    st.write("Training augmentation and evaluation examples are synthetic and AI-assisted; they are not messages collected from phones. Genuine public web messages are holdout-only and require source verification.")
    st.write("The project compares Naive Bayes and Logistic Regression with bag-of-words and TF-IDF features. Roman Urdu representation and the small local evaluation set limit generalization claims.")
    st.write("Private source files stay local. Only anonymised, reviewed, approved records may be shared.")
    st.write("Repository: https://github.com/syedshadan99/SMS-Spam-Detection")


def render() -> None:
    render_safety()
    render_about()
