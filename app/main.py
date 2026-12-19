"""Streamlit entry point for WildSense AI.

Run from the repository root with:
    streamlit run app/main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure repo root is on sys.path so imports like `from audio...` work
# regardless of where Streamlit is launched from on Windows/Linux/macOS.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.dashboard import render_dashboard  # noqa: E402
from utils.config import PROJECT_NAME  # noqa: E402


def main() -> None:
    """Configure page settings and render the WildSense AI dashboard."""
    st.set_page_config(
        page_title=PROJECT_NAME,
        page_icon="🌿",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    render_dashboard()


if __name__ == "__main__":
    main()
