"""
Databricks ML Lifecycle Manager - Streamlit entry point.

Run with:   streamlit run app.py
"""

import streamlit as st

st.set_page_config(page_title="Databricks ML Lifecycle Manager", page_icon="🧱",
                   layout="wide")

from views import (comparison, dashboard, datasets, experiments, monitoring,  # noqa: E402
                   predictions, registry_page, settings_page, training)
from views.common import get_settings, inject_css, mode_badge  # noqa: E402

inject_css()
settings = get_settings()

pages = {
    "Overview": [
        st.Page(dashboard.render, title="Dashboard", icon="📊", url_path="dashboard",
                default=True),
    ],
    "Build": [
        st.Page(datasets.render, title="Dataset Management", icon="🗂️", url_path="datasets"),
        st.Page(training.render, title="Model Training", icon="🏋️", url_path="training"),
        st.Page(experiments.render, title="Experiment Tracking", icon="🧪",
                url_path="experiments"),
        st.Page(comparison.render, title="Model Comparison", icon="📈", url_path="comparison"),
    ],
    "Deploy & Operate": [
        st.Page(registry_page.render, title="Model Registry", icon="📦", url_path="registry"),
        st.Page(predictions.render, title="Predictions", icon="🔮", url_path="predictions"),
        st.Page(monitoring.render, title="Monitoring", icon="📡", url_path="monitoring"),
    ],
    "Configure": [
        st.Page(settings_page.render, title="Settings", icon="⚙️", url_path="settings"),
    ],
}

with st.sidebar:
    st.markdown("### 🧱 ML Lifecycle Manager")
    st.markdown(mode_badge(settings), unsafe_allow_html=True)
    if "active_name" in st.session_state:
        st.caption(f"Active dataset: **{st.session_state.active_name}** "
                   f"(target: `{st.session_state.active_target}`)")
    else:
        st.caption("No active dataset yet — start at Dataset Management.")

st.navigation(pages).run()
