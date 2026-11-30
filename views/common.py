"""
common.py - Helpers shared by all Streamlit pages.
"""

import pandas as pd
import streamlit as st

from src.config import load_settings
from src.tracking import get_runs

CSS = """
<style>
.block-container {padding-top: 3.5rem;}
.mode-badge {display:inline-block; padding:4px 12px; border-radius:14px;
             font-weight:600; font-size:0.85rem; margin-bottom:0.5rem;}
.mode-local {background:#FFF4E5; color:#9A5B00; border:1px solid #F5C27A;}
.mode-cloud {background:#E7F6EC; color:#126B33; border:1px solid #8FD3A6;}
.card {border:1px solid rgba(128,128,128,0.25); border-radius:12px;
       padding:16px 18px; background:rgba(128,128,128,0.04); min-height:120px;}
.card h3 {margin:0; font-size:0.85rem; font-weight:500; opacity:0.75;}
.card p {margin:4px 0 0 0; font-size:1.7rem; font-weight:700;}
.card small {opacity:0.7;}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def get_settings():
    """Settings live in the session so the Settings page can change them."""
    if "settings" not in st.session_state:
        st.session_state.settings = load_settings()
    return st.session_state.settings


def mode_badge(settings) -> str:
    if settings.is_databricks:
        return ('<span class="mode-badge mode-cloud">☁️ Databricks Connected Mode — '
                f'{settings.databricks_host}</span>')
    return ('<span class="mode-badge mode-local">💻 Local Demo Mode — local MLflow '
            '(no Databricks)</span>')


def page_header(title: str, subtitle: str = ""):
    settings = get_settings()
    st.markdown(mode_badge(settings), unsafe_allow_html=True)
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def card(title: str, value, note: str = ""):
    st.markdown(f'<div class="card"><h3>{title}</h3><p>{value}</p><small>{note}</small></div>',
                unsafe_allow_html=True)


def where(settings) -> str:
    """Short text that says where an operation really happens."""
    return "Databricks workspace (cloud)" if settings.is_databricks else "this computer (local)"


@st.cache_data(ttl=60, show_spinner="Loading MLflow runs...")
def _cached_runs(cache_key: tuple, _settings) -> pd.DataFrame:
    return get_runs(_settings)


def load_runs(settings) -> pd.DataFrame:
    """Runs from MLflow; shows an error and returns an empty table on failure."""
    key = (settings.mode, settings.databricks_host, settings.experiment_name,
           settings.databricks_experiment_path, st.session_state.get("runs_version", 0))
    try:
        return _cached_runs(key, settings)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read MLflow runs from {where(settings)}: {exc}")
        return pd.DataFrame()


def refresh_runs():
    st.session_state.runs_version = st.session_state.get("runs_version", 0) + 1


def run_label(row) -> str:
    acc = row.get("accuracy")
    acc_txt = f"acc {acc:.3f}" if pd.notna(acc) else ""
    return f"{row['model_type']} · {row['run_id'][:8]} · {acc_txt} · {row.get('dataset', '')}"


def active_dataset():
    """Returns (df, name, target, features) or None if no dataset is active."""
    if "active_df" not in st.session_state:
        return None
    return (st.session_state.active_df, st.session_state.active_name,
            st.session_state.active_target, st.session_state.active_features)
