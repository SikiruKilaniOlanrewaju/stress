from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="Stress Detection System", page_icon="🧠", layout="wide")

from app.streamlit_app import run_app


run_app()

