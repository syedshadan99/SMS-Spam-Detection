import pandas as pd
import streamlit as st

from spamdetect.config import RESULTS_DIR


def render() -> None:
    st.subheader("Experiment Comparison")
    tables_dir = RESULTS_DIR / "tables"
    figures_dir = RESULTS_DIR / "figures"

    csv_files = sorted(tables_dir.glob("*.csv")) if tables_dir.exists() else []
    png_files = sorted(figures_dir.glob("*.png")) if figures_dir.exists() else []

    if not csv_files and not png_files:
        st.info("No saved experiment results found yet. Run the experiment scripts to populate results/tables and results/figures.")
        return

    for csv_path in csv_files:
        st.markdown(f"**{csv_path.stem}**")
        df = pd.read_csv(csv_path)
        st.dataframe(df, use_container_width=True)
        if "model" in df.columns and "f1" in df.columns:
            chart_df = df[["model", "f1"]].set_index("model")
            st.bar_chart(chart_df)

    for png_path in png_files:
        st.markdown(f"**{png_path.stem}**")
        st.image(str(png_path), use_container_width=True)
