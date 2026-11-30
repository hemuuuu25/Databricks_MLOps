"""Experiment Tracking - browse MLflow runs, parameters, metrics and artifacts."""

import pandas as pd
import streamlit as st

from src.tracking import configure_mlflow, experiment_url, get_run_details
from src.trainer import confusion_figure
from views.common import get_settings, load_runs, page_header, refresh_runs, run_label, where


def render():
    settings = get_settings()
    page_header("Experiment Tracking",
                f"All MLflow runs stored in {where(settings)}.")

    top = st.columns([1, 1, 1, 1])
    if top[0].button("🔄 Refresh runs"):
        refresh_runs()
        st.rerun()

    runs = load_runs(settings)
    if runs.empty:
        st.info("No runs yet. Train models on the **Model Training** page.")
        return

    try:
        exp_id = configure_mlflow(settings)
    except Exception:  # noqa: BLE001
        exp_id = ""
    url = experiment_url(settings, exp_id)
    if url:
        top[1].link_button("Open experiment in Databricks ↗", url)

    model_filter = st.multiselect("Model type", sorted(runs["model_type"].dropna().unique()))
    dataset_filter = st.multiselect("Dataset", sorted(runs["dataset"].dropna().unique()))
    view = runs.copy()
    if model_filter:
        view = view[view["model_type"].isin(model_filter)]
    if dataset_filter:
        view = view[view["dataset"].isin(dataset_filter)]

    cols = ["start_time", "model_type", "dataset", "accuracy", "precision", "recall",
            "f1_score", "roc_auc", "training_time_sec", "mode", "run_id"]
    st.dataframe(view[[c for c in cols if c in view]], width="stretch",
                 hide_index=True)
    st.caption(f"{len(view)} run(s)")

    if view.empty:
        return

    st.subheader("Run details")
    options = {run_label(row): row["run_id"] for _, row in view.iterrows()}
    choice = st.selectbox("Select a run", list(options.keys()))
    run_id = options[choice]
    try:
        details = get_run_details(settings, run_id)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load run: {exc}")
        return

    a, b = st.columns(2)
    with a:
        st.markdown("**Metrics**")
        st.dataframe(pd.DataFrame(details["metrics"].items(), columns=["metric", "value"]),
                     hide_index=True, width="stretch")
        st.markdown("**Tags**")
        st.json(details["tags"], expanded=False)
    with b:
        st.markdown("**Parameters**")
        st.dataframe(pd.DataFrame(details["params"].items(), columns=["param", "value"]),
                     hide_index=True, width="stretch")
        st.markdown("**Artifacts**")
        st.write(", ".join(f"`{p}`" for p in details["artifacts"]))
        st.caption("The trained model itself is stored as an MLflow *Logged Model* linked "
                   "to this run (URI below).")

    if details["confusion"]:
        st.plotly_chart(confusion_figure(details["confusion"]), width="stretch")
    st.code(f"run_id: {run_id}\nmodel URI: runs:/{run_id}/model", language="text")
    run_url = experiment_url(settings, details["experiment_id"], run_id)
    if run_url:
        st.markdown(f"[Open this run in Databricks ↗]({run_url})")
