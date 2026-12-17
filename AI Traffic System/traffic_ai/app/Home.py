"""Main Streamlit entrypoint with plain-text sidebar navigation and shared dark theme."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_theme import inject_theme_css  # noqa: E402
from db.init_db import init_database  # noqa: E402


def main() -> None:
    st.set_page_config(
        page_title="TrafficAI | Violation Monitor",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_database()
    inject_theme_css()

    pages = [
        st.Page("pages/1_Overview.py", title="Overview", default=True),
        st.Page("pages/2_Live_Monitor.py", title="Live Monitor"),
        st.Page("pages/3_Violations.py", title="Violations"),
        st.Page("pages/4_Evidence_Gallery.py", title="Evidence Gallery"),
        st.Page("pages/5_Verification.py", title="Verification"),
    ]
    nav = st.navigation(pages)
    nav.run()


if __name__ == "__main__":
    main()
