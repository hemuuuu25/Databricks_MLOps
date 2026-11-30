"""Model Training - train the three classifiers and log them to MLflow."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src import monitoring
from src.trainer import DEFAULT_PARAMS, MODEL_TYPES, confusion_figure, train_and_log
from src.tracking import experiment_url
from views.common import active_dataset, get_settings, page_header, refresh_runs, where


def _param_inputs() -> dict:
    """Parameter widgets for every model type."""
    params = {}
    with st.expander("⚙️ Logistic Regression parameters"):
        d = DEFAULT_PARAMS["Logistic Regression"]
        params["Logistic Regression"] = {
            "C": st.number_input("C (inverse regularisation)", 0.001, 100.0, d["C"], 0.1,
                                 key="lr_c"),
            "max_iter": st.number_input("max_iter", 100, 5000, d["max_iter"], 100, key="lr_it"),
            "solver": st.selectbox("solver", ["lbfgs", "liblinear", "saga"], key="lr_solver"),
        }
    with st.expander("⚙️ Random Forest parameters"):
        d = DEFAULT_PARAMS["Random Forest"]
        params["Random Forest"] = {
            "n_estimators": st.slider("n_estimators", 10, 500, d["n_estimators"], 10,
                                      key="rf_n"),
            "max_depth": st.slider("max_depth (0 = no limit)", 0, 30, d["max_depth"],
                                   key="rf_d"),
            "min_samples_split": st.slider("min_samples_split", 2, 20,
                                           d["min_samples_split"], key="rf_s"),
        }
    with st.expander("⚙️ Decision Tree parameters"):
        d = DEFAULT_PARAMS["Decision Tree"]
        params["Decision Tree"] = {
            "max_depth": st.slider("max_depth (0 = no limit)", 0, 30, d["max_depth"],
                                   key="dt_d"),
            "criterion": st.selectbox("criterion", ["gini", "entropy", "log_loss"], key="dt_c"),
            "min_samples_split": st.slider("min_samples_split", 2, 20,
                                           d["min_samples_split"], key="dt_s"),
        }
    return params


def render():
    settings = get_settings()
    page_header("Model Training",
                "Train Logistic Regression, Random Forest and Decision Tree. "
                "Every model is logged as an MLflow run.")

    active = active_dataset()
    if active is None:
        st.warning("No active dataset. Open **Dataset Management** and click "
                   "**Use this dataset** first.")
        return
    df, name, target, features = active
    st.info(f"Dataset **{name}** · {len(df)} rows · target **{target}** · "
            f"{len(features)} features · runs will be logged to **{where(settings)}**")

    left, right = st.columns([1, 2])
    with left:
        models = st.multiselect("Models to train", MODEL_TYPES, default=MODEL_TYPES)
        test_size = st.slider("Test set size", 0.1, 0.5, 0.2, 0.05)
        random_state = st.number_input("Random state", 0, 9999, 42)
    with right:
        params = _param_inputs()

    if st.button("🚀 Train selected models", type="primary", disabled=not models):
        bar = st.progress(0.0, text="Starting...")

        def progress(done, total, text):
            bar.progress(done / total, text=text)

        try:
            with st.spinner(f"Training and logging to MLflow ({where(settings)})..."):
                results = train_and_log(df, target, features, models, params, settings, name,
                                        test_size=test_size, random_state=int(random_state),
                                        progress=progress)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Training failed: {exc}")
            return
        st.session_state.last_results = results
        refresh_runs()
        best = max(results, key=lambda r: r["f1_score"])
        monitoring.log_activity(settings.mode, "Models trained",
                                f"{len(results)} runs on {name}; best {best['model_type']} "
                                f"(F1 {best['f1_score']:.3f})")
        st.success(f"Trained {len(results)} model(s). Runs saved in MLflow on "
                   f"{where(settings)}.")

    results = st.session_state.get("last_results")
    if not results:
        return

    st.subheader("Results of the last training")
    table = pd.DataFrame([{k: v for k, v in r.items() if k not in ("confusion",)}
                          for r in results])
    show_cols = [c for c in ["model_type", "accuracy", "precision", "recall", "f1_score",
                             "roc_auc", "training_time_sec", "run_id"] if c in table]
    st.dataframe(table[show_cols], width="stretch", hide_index=True)

    long = table.melt(id_vars="model_type",
                      value_vars=["accuracy", "precision", "recall", "f1_score"],
                      var_name="metric")
    fig = px.bar(long, x="metric", y="value", color="model_type", barmode="group",
                 text_auto=".3f", range_y=[0, 1.05])
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")

    tabs = st.tabs([r["model_type"] for r in results])
    for tab, r in zip(tabs, results):
        with tab:
            st.plotly_chart(confusion_figure(r["confusion"]), width="stretch",
                            key=f"cm_{r['run_id']}")
            url = experiment_url(settings, r["experiment_id"], r["run_id"])
            if url:
                st.markdown(f"[Open this run in the Databricks workspace ↗]({url})")
            else:
                st.caption(f"Run ID `{r['run_id']}` (local MLflow — view with "
                           "`mlflow ui --backend-store-uri sqlite:///mlflow.db`)")
