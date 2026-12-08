# Project: CineNext AI — Team 39
# File: app/apply_theme.py
# Owner: @frontend
# AI Model: Gemini 4 Hydrogen (XHigh)
# Responsible Student: Quách Tú Mỹ
# Purpose: Single-job helper injecting theme.css cleanly into Streamlit pages

from pathlib import Path

import streamlit as st

_THEME_CSS_PATH = Path(__file__).resolve().parent / "assets" / "theme.css"


def apply_theme() -> None:
    """Read app/assets/theme.css and inject dark cinematic CSS into the Streamlit page."""
    if not _THEME_CSS_PATH.is_file():
        return
    css_text = _THEME_CSS_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)
