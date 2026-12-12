import streamlit as st


def render(explanation: dict | None = None) -> None:
    st.subheader("Why?")
    if explanation is None:
        st.info("Analyze a message to see which words pushed the prediction toward spam or ham.")
        return

    label = str(explanation.get("label", "ham")).upper()
    score = float(explanation.get("spam_probability", 0.0))
    spam_words = explanation.get("spam_words", [])
    ham_words = explanation.get("ham_words", [])

    st.write(f"Decision: **{label}**")
    st.write(f"Model spam score (not a guaranteed probability): **{score:.4f}**")

    if not spam_words and not ham_words:
        st.info("No known words from the training vocabulary appeared in this message.")
        return

    all_weights = [abs(w) for _, w in spam_words] + [abs(w) for _, w in ham_words]
    max_weight = max(all_weights) if all_weights else 1.0
    if max_weight <= 0:
        max_weight = 1.0

    col_spam, col_ham = st.columns(2)
    with col_spam:
        st.markdown("**Words pushing toward SPAM**")
        if not spam_words:
            st.write("No spam-indicating words in this message.")
        else:
            for token, weight in spam_words:
                ratio = min(max(abs(weight) / max_weight, 0.0), 1.0)
                st.write(f"`{token}` (+{abs(weight):.3f})")
                st.progress(ratio)

    with col_ham:
        st.markdown("**Words pushing toward HAM**")
        if not ham_words:
            st.write("No ham-indicating words in this message.")
        else:
            for token, weight in ham_words:
                ratio = min(max(abs(weight) / max_weight, 0.0), 1.0)
                st.write(f"`{token}` (-{abs(weight):.3f})")
                st.progress(ratio)
