import streamlit as st

import compare_tab
import info_panels
import why_panel


def main() -> None:
    st.title("SMS Spam Detection")
    why_panel.render()
    compare_tab.render()
    info_panels.render()


if __name__ == "__main__":
    main()
