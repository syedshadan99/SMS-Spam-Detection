from html import escape
import streamlit as st


def render(explanation: dict | None = None) -> None:
    st.subheader("Why this prediction?")
    st.caption("Token contributions indicate the direction and relative strength of model evidence.")
    if explanation is None:
        st.info("Analyze a message to see which words pushed the prediction toward spam or ham.")
        return
    if explanation.get("why_unsupported"):
        st.info(explanation["why_unsupported"])
        return
    spam_words = explanation.get("spam_words", [])
    ham_words = explanation.get("ham_words", [])
    if not spam_words and not ham_words:
        st.info("No known words in this message.")
        return
    maximum = max([abs(w) for _, w in spam_words + ham_words] or [1.0]) or 1.0
    for col, words, name, color, sign in zip(st.columns(2), [spam_words, ham_words], ["SPAM evidence", "HAM evidence"], ["#FF8B83", "#86E8B1"], ["+", "−"]):
        with col:
            with st.container(border=True):
                st.markdown(f'<h3 style="color:{color}">{name}</h3>', unsafe_allow_html=True)
                if not words:
                    st.caption("No indicating words in this message.")
                for token, weight in words:
                    ratio = min(100., max(0., abs(weight)/maximum*100))
                    st.markdown(f'<div class="ff-evidence"><div class="ff-token"><code>{escape(str(token))}</code><span>{sign}{abs(weight):.3f}</span></div><div class="track"><div class="fill" style="width:{ratio:.3f}%;background:{color}"></div></div></div>', unsafe_allow_html=True)
