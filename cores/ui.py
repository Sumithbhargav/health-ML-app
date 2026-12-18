"""Small Streamlit helpers shared by the pages."""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from .disclaimer import FULL_TEXT, RESULT_FOOTER

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = Path(os.environ.get("MODELS_DIR", ROOT / "models"))
LUNG_DIR = MODELS_DIR / "lung"
DIABETES_DIR = MODELS_DIR / "diabetes"


def page_setup(title: str, icon: str):
    st.set_page_config(page_title=f"{title} · Health ML Estimator", page_icon=icon, layout="wide")
    st.markdown(
        """<style>
        .verdict {border-radius: 10px; padding: 1rem 1.25rem; margin: .25rem 0 1rem 0; border: 1px solid rgba(0,0,0,.08);}
        .verdict h3 {margin: 0 0 .25rem 0;}
        .verdict p {margin: 0;}
        .v-pos {background: #fdecea;} .v-neg {background: #e8f5e9;} .v-mixed {background: #fff8e1;}
        .estimate-tag {display:inline-block; font-size:.78rem; font-weight:600; letter-spacing:.02em;
                       background:#eef2f7; color:#334155; border-radius:999px; padding:.15rem .6rem; margin-bottom:.4rem;}
        </style>""",
        unsafe_allow_html=True,
    )


def disclaimer_banner():
    st.warning(FULL_TEXT, icon="⚕️")


def result_footer():
    st.info(RESULT_FOOTER)


def verdict_box(title: str, body: str, tone: str):
    """tone: 'pos' (red-ish), 'neg' (green-ish) or 'mixed' (amber)."""
    st.markdown(
        f'<div class="verdict v-{tone}"><span class="estimate-tag">ML ESTIMATE · EDUCATIONAL ONLY · NOT A DIAGNOSIS</span>'
        f"<h3>{title}</h3><p>{body}</p></div>",
        unsafe_allow_html=True,
    )


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"
