import pandas as pd
import streamlit as st

from spamdetect.config import FIGURES_DIR, TABLES_DIR

TABLES = {
    "e3_compare_models": ("E3: UCI validation model selection candidates", {"experiment", "split", "cleaner", "features", "model", "params", "imbalance", "f1", "fp"}, "e3_model_comparison.png"),
    "e4_imbalance": ("E4: UCI validation training-only imbalance comparison", {"experiment", "split", "model", "params", "imbalance", "f1", "fp"}, "e4_imbalance.png"),
    "e5_bow_vs_tfidf": ("E5: UCI validation cleaner and feature comparison", {"cleaner", "features", "vocab_size", "f1"}, "e5_bow_vs_tfidf.png"),
    "final_test_metrics": ("Frozen configuration: UCI internal test", {"split", "model", "params", "precision", "recall", "f1", "fp", "fn"}, "final_confusion_matrix.png"),
    "e1_e2_uci_vs_local": ("E1/E2: Local holdout and UCI test (sources identified separately)", {"experiment", "split", "evaluation_source", "params", "fp", "fn"}, "e1_e2_confusion.png"),
    "e6_spammy_words": ("E6: Global token evidence from final training data", {"token", "direction", "score", "training_occurrences"}, "e6_spammy_words.png"),
    "e7_summary": ("E7: Synthetic tricky ham challenge (not real-world data)", {"total_tricky", "incorrectly_predicted_spam", "false_positive_rate"}, None),
}


def render() -> None:
    st.subheader("Compare models and experiments")
    any_valid = False
    for name, (description, required, figure_name) in TABLES.items():
        path = TABLES_DIR / f"{name}.csv"
        if not path.is_file():
            st.info(f"{description}: no result yet. Run its approved experiment after the data gates pass.")
            continue
        try:
            frame = pd.read_csv(path, encoding="utf-8")
        except (OSError, UnicodeError, pd.errors.ParserError):
            st.warning(f"{name}.csv cannot be read. Rerun its experiment.")
            continue
        if not required.issubset(frame.columns):
            st.warning(f"{name}.csv has an older or incompatible schema. Rerun the V2 experiment.")
            continue
        any_valid = True
        st.markdown(f"**{description}**")
        st.dataframe(frame, use_container_width=True)
        figure = FIGURES_DIR / figure_name if figure_name else None
        if figure is not None and figure.is_file():
            st.image(str(figure), use_container_width=True)
    if not any_valid:
        st.info("No V2-compatible measured result tables are available yet.")
