"""Predictions - single and batch predictions with downloadable results."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src import monitoring, predictor, registry
from src.config import SAMPLE_DIR
from src.data_utils import load_csv
from src.tracking import load_feature_schema
from views.common import get_settings, load_runs, page_header, run_label


def build_sources(settings) -> dict:
    """Every place a prediction can come from -> description dict."""
    sources = {}
    model = settings.registered_model_full_name

    if settings.is_databricks:
        try:
            from src import serving

            status = serving.endpoint_status(settings)
            if status.get("exists") and status["served"]:
                version = status["served"][0]["version"]
                label = (f"☁️ Databricks Serving endpoint '{status['name']}' "
                         f"(v{version}, {status['ready']})")
                sources[label] = {"kind": "endpoint", "version": version,
                                  "run_id": registry.get_version_run_id(settings, version),
                                  "model": model, "ready": status["ready"]}
        except Exception as exc:  # noqa: BLE001
            st.caption(f"Serving endpoint not available: {exc}")

    try:
        versions = registry.list_versions(settings)
    except Exception:  # noqa: BLE001
        versions = pd.DataFrame()
    where = "Unity Catalog model, run in this app" if settings.is_databricks else "local registry"
    if not versions.empty:
        versions = versions.sort_values("aliases", ascending=False)  # champion first
        for _, row in versions.iterrows():
            alias = f" @{row['aliases']}" if row["aliases"] else ""
            label = f"📦 {model} v{row['version']}{alias} ({where})"
            sources[label] = {"kind": "registry", "version": row["version"],
                              "run_id": row["run_id"], "model": model}

    runs = load_runs(settings)
    if not runs.empty:
        for _, row in runs.sort_values("f1_score", ascending=False).head(10).iterrows():
            sources[f"🧪 Run: {run_label(row)}"] = {
                "kind": "run", "version": "run", "run_id": row["run_id"],
                "model": row["model_type"]}
    return sources


def _set_batch(df, name):
    """Remember the batch input; forget old results when the input changes."""
    if st.session_state.get("batch_name") != name:
        st.session_state.pop("batch_results", None)
    st.session_state.batch_df = df
    st.session_state.batch_name = name


def _run_prediction(settings, source, raw, request_type):
    try:
        with st.spinner("Predicting..."):
            results, latency = predictor.predict(settings, source, raw)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Prediction failed: {exc}")
        return None
    monitoring.log_predictions(
        results, raw, request_type=request_type, mode=settings.mode,
        source=source["kind"], model=source["model"], model_version=source["version"],
        latency_ms=latency,
    )
    return results, latency


def render():
    settings = get_settings()
    page_header("Predictions", "Individual and batch predictions with downloadable results.")

    sources = build_sources(settings)
    if not sources:
        st.info("No model available. Train a model (and ideally register it) first.")
        return
    label = st.selectbox("Prediction source", list(sources.keys()))
    source = sources[label]
    if source["kind"] == "endpoint":
        st.caption("Requests go over HTTPS to Databricks Model Serving (real cloud inference).")
        if source.get("ready") != "READY":
            st.warning("The endpoint is not READY yet — requests may fail until it is.")
    else:
        st.caption("The model is loaded from MLflow and executed inside this Streamlit app.")

    try:
        schema = load_feature_schema(settings, source["run_id"])
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load the model's feature schema: {exc}")
        return

    single_tab, batch_tab = st.tabs(["🧍 Individual prediction", "📄 Batch prediction"])

    with single_tab:
        with st.form("single_form"):
            values = {}
            cols = st.columns(3)
            for i, feature in enumerate(schema["features"]):
                box = cols[i % 3]
                if feature in schema["numeric"]:
                    info = schema["numeric"][feature]
                    is_int = float(info["min"]).is_integer() and float(info["max"]).is_integer()
                    values[feature] = box.number_input(
                        feature, value=float(round(info["median"], 2)),
                        step=1.0 if is_int else 0.1, format="%.0f" if is_int else "%.2f",
                        help=f"training range {info['min']:g} – {info['max']:g}")
                else:
                    values[feature] = box.selectbox(feature, schema["categorical"][feature])
            submitted = st.form_submit_button("🔮 Predict", type="primary")
        if submitted:
            raw = pd.DataFrame([values])
            out = _run_prediction(settings, source, raw, "single")
            if out:
                results, latency = out
                pred = results["prediction"].iloc[0]
                a, b, c = st.columns(3)
                a.metric(f"Predicted {schema['target']}", pred)
                if "confidence" in results:
                    b.metric("Confidence", f"{results['confidence'].iloc[0]:.1%}")
                c.metric("Latency", f"{latency:.1f} ms")

    with batch_tab:
        file = st.file_uploader("Upload a CSV with the feature columns", type=["csv"],
                                key="batch_file")
        st.caption(f"Required columns: {', '.join(schema['features'])}")
        if st.button("Use 25 rows from the sample dataset instead"):
            sample = load_csv(SAMPLE_DIR / "customer_churn.csv")
            _set_batch(sample.head(25), "sample (25 rows)")
        elif file is not None:
            try:
                _set_batch(load_csv(file), file.name)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not read CSV: {exc}")

        batch = st.session_state.get("batch_df")
        if batch is not None:
            st.write(f"Input: **{st.session_state.batch_name}** — {len(batch)} rows")
            st.dataframe(batch.head(10), width="stretch", hide_index=True)
            if st.button("🔮 Run batch prediction", type="primary"):
                out = _run_prediction(settings, source, batch, "batch")
                if out:
                    st.session_state.batch_results = out
            if "batch_results" in st.session_state:
                results, latency = st.session_state.batch_results
                st.success(f"{len(results)} predictions in {latency:.1f} ms")
                st.dataframe(results, width="stretch", hide_index=True)
                counts = results["prediction"].value_counts().reset_index()
                counts.columns = ["prediction", "count"]
                fig = px.pie(counts, names="prediction", values="count", hole=0.4,
                             title="Predicted classes")
                fig.update_layout(height=300, margin=dict(l=10, r=10, t=50, b=10))
                st.plotly_chart(fig, width="stretch")
                st.download_button("⬇️ Download predictions (CSV)",
                                   results.to_csv(index=False).encode("utf-8"),
                                   file_name="predictions.csv", mime="text/csv")
