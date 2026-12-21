import pandas as pd
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from html import escape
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
    "distilbert_metrics": ("Bonus: DistilBERT vs Baseline on UCI internal test", {"model", "split", "accuracy", "precision", "recall", "f1", "fp", "fn"}, None),
}


def _metric_figure(values, rows, metric):
    canvas = "#222C1A"
    text = "#DCE8C9"
    lime = "#CFFF74"
    fig = Figure(figsize=(10, max(2.5, 0.34 * len(values) + 1.3)), facecolor=canvas, layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111, facecolor=canvas)
    y = np.arange(len(values))
    colors = ["#FF8B83" if v < 0 else lime for v in values]
    ax.barh(y, values, height=0.64, color=colors, edgecolor="none", zorder=3)
    ax.set_yticks(y, labels=[str(r) for r in rows])
    ax.invert_yaxis()
    ax.set_ylabel("Table row (1-based)", color=text)
    ax.set_xlabel(metric.replace("_", " ").upper(), color=text)
    ax.tick_params(colors=text, labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#46543A", linewidth=0.7, alpha=0.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    low = min(0.0, float(values.min()))
    high = max(0.0, float(values.max()))
    if metric in {"f1", "precision", "recall", "accuracy", "macro_f1", "fpr", "false_positive_rate"} and low >= 0 and high <= 1:
        high = 1.0
    span = high - low or 1.0
    ax.set_xlim(low - (0.15 * span if low < 0 else 0), high + 0.18 * span)
    ax.axvline(0, color="#81916F", linewidth=0.8, zorder=2)
    for i, v in enumerate(values):
        label = f"{v:.0f}" if metric in {"fp", "fn", "total_tricky", "incorrectly_predicted_spam", "training_occurrences", "vocab_size"} else f"{v:.4f}"
        ax.annotate(label, (v, i), xytext=(5 if v >= 0 else -5, 0), textcoords="offset points", ha="left" if v >= 0 else "right", va="center", color=text, fontsize=9, zorder=4)
    return fig


def render() -> None:
    st.title("Model insights")
    st.caption("Measured experiments · Validation and test results")
    selected = st.selectbox("Experiment", list(TABLES), format_func=lambda k: TABLES[k][0])
    any_valid = False
    for name, (description, required, figure_name) in TABLES.items():
        if name != selected:
            continue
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
        metrics = [k for k in ("f1", "precision", "recall", "accuracy", "macro_f1", "fpr", "fp", "fn", "score", "false_positive_rate", "total_tricky", "incorrectly_predicted_spam", "training_occurrences", "vocab_size") if k in frame and np.isfinite(pd.to_numeric(frame[k], errors="coerce").to_numpy(dtype=float)).any()]
        if metrics:
            metric = st.selectbox("Chart metric", metrics, key=f"insights_metric_{name}")
            values = pd.to_numeric(frame[metric], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(values)
            if valid.any():
                fig = _metric_figure(values[valid], np.arange(1, len(frame) + 1)[valid], metric)
                st.pyplot(fig, clear_figure=True)
                st.caption("Bars show measured values. Row numbers correspond to the table below.")
                if not valid.all():
                    st.caption(f"{int((~valid).sum())} missing or non-finite values omitted from the chart only.")
        else:
            st.info("No finite numeric chart metrics are available for this experiment.")
        with st.expander("Measured result table", expanded=True):
            headers = "".join(f"<th scope='col'>{escape(str(c))}</th>" for c in frame.columns)
            rows = "".join("<tr><th scope='row'>" + str(i) + "</th>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>" for i, row in enumerate(frame.itertuples(index=False, name=None), 1))
            st.markdown(f'<div class="ff-table-scroll" tabindex="0" role="region" aria-label="Measured results"><table class="ff-table"><thead><tr><th scope="col">Row</th>{headers}</tr></thead><tbody>{rows}</tbody></table></div>', unsafe_allow_html=True)
        figure = FIGURES_DIR / figure_name if figure_name else None
        if figure is not None and figure.is_file():
            with st.expander("Original experiment figure (archival)", expanded=False):
                st.caption("Original research figure, unchanged from the measured results. Its source colors may differ from the application theme.")
                st.download_button("Download original figure", data=figure.read_bytes(), file_name=figure.name, mime="image/png")
    if not any_valid:
        st.info("No V2-compatible measured result tables are available yet.")
