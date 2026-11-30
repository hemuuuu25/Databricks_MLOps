"""Settings - Databricks connection and execution configuration."""

from dataclasses import replace

import streamlit as st

from src import monitoring
from src.config import DATABRICKS, LOCAL, LOCAL_ARTIFACT_DIR, LOCAL_MLFLOW_DB, save_to_env_file
from src.tracking import local_tracking_uri
from views.common import get_settings, page_header, refresh_runs


def render():
    settings = get_settings()
    page_header("Settings", "Databricks connection and execution configuration.")

    st.subheader("Execution mode")
    mode = st.radio(
        "Where should MLflow tracking, registry and serving run?",
        [LOCAL, DATABRICKS], index=0 if settings.mode == LOCAL else 1, horizontal=True,
        format_func=lambda m: ("💻 Local Demo Mode" if m == LOCAL
                               else "☁️ Databricks Connected Mode"),
    )

    st.subheader("Databricks connection")
    st.caption("Credentials are kept in memory for this session. 'Save to .env' writes them "
               "to the local .env file, which is ignored by Git.")
    with st.form("settings_form"):
        a, b = st.columns(2)
        host = a.text_input("Workspace URL (DATABRICKS_HOST)", settings.databricks_host,
                            placeholder="https://dbc-xxxxxxxx-xxxx.cloud.databricks.com")
        token = b.text_input("Personal access token (DATABRICKS_TOKEN)",
                             settings.databricks_token, type="password")
        exp_path = a.text_input("Databricks experiment path (optional)",
                                settings.databricks_experiment_path,
                                placeholder="/Users/<you>/ml-lifecycle-manager")
        exp_name = b.text_input("Experiment name", settings.experiment_name)
        catalog = a.text_input("Unity Catalog catalog", settings.uc_catalog)
        schema = b.text_input("Unity Catalog schema", settings.uc_schema)
        model = a.text_input("Registered model name", settings.model_name)
        endpoint = b.text_input("Serving endpoint name", settings.serving_endpoint)
        apply_btn = st.form_submit_button("✅ Apply for this session", type="primary")
        save_btn = st.form_submit_button("💾 Apply and save to .env")

    if apply_btn or save_btn:
        new = replace(settings, mode=mode, databricks_host=host.strip().rstrip("/"),
                      databricks_token=token.strip(), databricks_experiment_path=exp_path.strip(),
                      experiment_name=exp_name.strip() or "ml-lifecycle-manager",
                      uc_catalog=catalog.strip(), uc_schema=schema.strip(),
                      model_name=model.strip(), serving_endpoint=endpoint.strip())
        if new.is_databricks and not new.has_credentials:
            st.error("Databricks mode needs both the workspace URL and a token.")
        else:
            st.session_state.settings = new
            for key in ("last_results", "batch_results", "endpoint_status"):
                st.session_state.pop(key, None)
            refresh_runs()
            if save_btn:
                save_to_env_file({
                    "APP_MODE": new.mode, "DATABRICKS_HOST": new.databricks_host,
                    "DATABRICKS_TOKEN": new.databricks_token,
                    "DATABRICKS_EXPERIMENT_PATH": new.databricks_experiment_path,
                    "MLFLOW_EXPERIMENT_NAME": new.experiment_name, "UC_CATALOG": new.uc_catalog,
                    "UC_SCHEMA": new.uc_schema, "MODEL_NAME": new.model_name,
                    "SERVING_ENDPOINT_NAME": new.serving_endpoint,
                })
            monitoring.log_activity(new.mode, "Settings changed",
                                    f"mode={new.mode}{' (saved to .env)' if save_btn else ''}")
            st.success("Settings applied" + (" and saved to .env" if save_btn else "") + ".")
            st.rerun()

    settings = get_settings()
    st.subheader("Connection test")
    st.caption("Runs real API calls against your workspace: authentication, catalog, schema, "
               "MLflow experiment and Model Serving.")
    a, b = st.columns(2)
    if a.button("🔌 Test Databricks connection", disabled=not settings.has_credentials):
        from src.databricks_client import test_connection

        with st.spinner("Contacting Databricks..."):
            result = test_connection(settings)
        for name, passed, message in result["checks"]:
            (st.success if passed else st.error)(f"**{name}** — {message}")
        if result["ok"]:
            st.balloons()
    if b.button("🏗️ Create Unity Catalog schema", disabled=not settings.has_credentials):
        from src.databricks_client import ensure_schema

        try:
            st.success(ensure_schema(settings))
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not create schema: {exc}")
    if not settings.has_credentials:
        st.info("Add a workspace URL and token above to enable these buttons.")

    st.subheader("Current configuration")
    config = settings.to_dict()
    config["registered_model_full_name"] = settings.registered_model_full_name
    if not settings.is_databricks:
        config["local_tracking_uri"] = local_tracking_uri()
        config["local_artifacts"] = str(LOCAL_ARTIFACT_DIR)
        config["local_db_exists"] = LOCAL_MLFLOW_DB.exists()
    st.json(config)
