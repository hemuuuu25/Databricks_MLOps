"""Dashboard - overview of the whole ML lifecycle."""

import plotly.express as px
import streamlit as st

from src import monitoring, registry
from src.data_utils import list_datasets
from views.common import card, get_settings, load_runs, page_header, refresh_runs


def render():
    settings = get_settings()
    page_header("Dashboard", "Overview of datasets, experiments, models and predictions.")

    runs = load_runs(settings)
    datasets = list_datasets()
    try:
        versions = registry.list_versions(settings)
    except Exception as exc:  # noqa: BLE001
        versions = None
        st.warning(f"Model registry not reachable: {exc}")
    preds = monitoring.read_predictions()

    best_acc = runs["accuracy"].max() if not runs.empty else None
    best_model = runs.loc[runs["accuracy"].idxmax(), "model_type"] if not runs.empty else "-"

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        card("Experiment runs", len(runs),
             "Databricks MLflow" if settings.is_databricks else "local MLflow")
    with c2:
        card("Datasets", len(datasets), "sample + uploaded")
    with c3:
        card("Trained models", runs["model_type"].count() if not runs.empty else 0,
             "logged MLflow models")
    with c4:
        card("Best accuracy", f"{best_acc:.3f}" if best_acc is not None else "-", best_model)
    with c5:
        card("Registered versions",
             len(versions) if versions is not None else "?",
             "Unity Catalog" if settings.is_databricks else "local registry")

    st.write("")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Best score per model type")
        if runs.empty:
            st.info("No experiments yet. Go to **Dataset Management**, choose a dataset, "
                    "then train models on **Model Training**.")
        else:
            best = (runs.groupby("model_type")[["accuracy", "precision", "recall", "f1_score"]]
                    .max().reset_index().melt(id_vars="model_type", var_name="metric"))
            fig = px.bar(best, x="model_type", y="value", color="metric", barmode="group",
                         text_auto=".3f", range_y=[0, 1.05])
            fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10),
                              xaxis_title="", yaxis_title="score")
            st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("Predictions served")
        summary = monitoring.prediction_summary(preds)
        a, b = st.columns(2)
        a.metric("Total predictions", summary["total"])
        b.metric("Avg latency (ms)", summary["avg_latency"])
        a.metric("Requests", summary["requests"])
        b.metric("Latest model version", summary["latest_version"])

    st.subheader("Recent activity")
    activity = monitoring.read_activity(limit=12)
    if activity.empty:
        st.caption("Nothing yet.")
    else:
        st.dataframe(activity, width="stretch", hide_index=True)

    with st.expander("How to demo the full lifecycle (quick guide)"):
        st.markdown(
            "1. **Dataset Management** → use the sample `customer_churn.csv`, target `churn`, "
            "click *Use this dataset*.\n"
            "2. **Model Training** → train all three models (each becomes an MLflow run).\n"
            "3. **Experiment Tracking / Model Comparison** → inspect runs and pick the best.\n"
            "4. **Model Registry** → register the best model (Unity Catalog in cloud mode) "
            "and deploy it to Model Serving (cloud mode).\n"
            "5. **Predictions** → single and batch predictions, download results.\n"
            "6. **Monitoring** → prediction count, latency and history."
        )
    if st.button("🔄 Refresh dashboard"):
        refresh_runs()
        st.rerun()
