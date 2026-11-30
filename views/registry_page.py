"""Model Registry - register the best model, manage versions/aliases and deploy."""

import streamlit as st

from src import monitoring, registry
from views.common import get_settings, load_runs, page_header, run_label

METRICS = ["f1_score", "accuracy", "precision", "recall"]


def _register_section(settings, runs):
    st.subheader("1 · Register a model")
    metric = st.selectbox("Choose the best run by", METRICS)
    ordered = runs.sort_values(metric, ascending=False)
    labels = {run_label(row): row["run_id"] for _, row in ordered.iterrows()}
    choice = st.selectbox("Run to register (best one is first)", list(labels.keys()))
    run_id = labels[choice]

    target_name = settings.registered_model_full_name
    where_txt = ("Unity Catalog (Databricks)" if settings.is_databricks
                 else "local MLflow registry (mlflow.db)")
    st.caption(f"Will be registered as **{target_name}** in the {where_txt}.")
    description = st.text_input("Version description (optional)",
                                value=f"Best {metric} model from the ML Lifecycle Manager")
    champion = st.checkbox("Set alias **@champion** on the new version", value=True)

    if st.button("📦 Register model", type="primary"):
        try:
            with st.spinner(f"Registering in {where_txt}..."):
                info = registry.register_model(settings, run_id, champion, description)
            monitoring.log_activity(settings.mode, "Model registered",
                                    f"{info['name']} v{info['version']} "
                                    f"(run {run_id[:8]}){' @champion' if champion else ''}")
            st.success(f"Registered **{info['name']}** version **{info['version']}** "
                       f"in the {where_txt}.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Registration failed: {exc}")
            if settings.is_databricks:
                st.info("Check that the schema exists (Settings → Create UC schema) and that "
                        "you have CREATE MODEL permission on it.")


def _versions_section(settings):
    st.subheader("2 · Registered versions")
    try:
        versions = registry.list_versions(settings)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read the registry: {exc}")
        return None
    if versions.empty:
        st.info("No versions registered yet.")
        return versions
    st.dataframe(versions, width="stretch", hide_index=True)

    a, b, c = st.columns([2, 2, 1])
    version = a.selectbox("Version", versions["version"].tolist())
    alias = b.text_input("Alias", value=registry.CHAMPION)
    c.write("")
    c.write("")
    if c.button("Set alias"):
        try:
            registry.set_alias(settings, version, alias.strip())
            monitoring.log_activity(settings.mode, "Alias set", f"@{alias} -> v{version}")
            st.success(f"@{alias} now points to version {version}")
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not set alias: {exc}")
    return versions


def _deploy_section(settings, versions):
    st.subheader("3 · Deployment")
    if not settings.is_databricks:
        st.info(
            "**Databricks Model Serving is a cloud feature** and is only used in Databricks "
            "Connected Mode. In Local Demo Mode the registered model is loaded directly by "
            "the **Predictions** page (in-process serving).\n\n"
            "Optional local REST API (run in a terminal):"
        )
        st.code(f"mlflow models serve -m \"models:/{settings.registered_model_full_name}"
                f"@champion\" -p 5001 --env-manager local", language="powershell")
        return

    from src import serving

    st.caption(f"Endpoint name: **{settings.serving_endpoint}** (change it in Settings). "
               "Serverless CPU, size Small, scale-to-zero enabled.")
    if versions is None or versions.empty:
        st.info("Register a model version first.")
        return

    a, b, c = st.columns(3)
    version = a.selectbox("Version to deploy", versions["version"].tolist(), key="deploy_v")
    if b.button("🚀 Deploy / update endpoint", type="primary"):
        try:
            msg = serving.deploy_model(settings, version)
            monitoring.log_activity(settings.mode, "Deployment requested", msg)
            st.success(msg + ". Deployment usually takes 5–15 minutes; use "
                       "**Check status** to follow it.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Deployment request failed: {exc}")
    if c.button("🔍 Check status") or "endpoint_status" in st.session_state:
        try:
            status = serving.endpoint_status(settings)
            st.session_state.endpoint_status = status
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read endpoint status: {exc}")
            status = None
        if status is not None:
            if not status["exists"]:
                st.warning("Endpoint does not exist yet.")
            else:
                ready = status["ready"]
                (st.success if ready == "READY" else st.warning)(
                    f"Endpoint **{status['name']}** — ready: **{ready}**, "
                    f"config update: **{status['config_update']}**")
                if status["served"]:
                    st.dataframe(status["served"], width="stretch", hide_index=True)
                if status["pending_version"]:
                    st.caption(f"Pending deployment of version {status['pending_version']}")
                st.markdown(f"[Open endpoint in Databricks ↗]({status['url']})")
                st.code(status["invocation_url"], language="text")

    with st.expander("Delete endpoint (frees one of the Free Edition endpoint slots)"):
        sure = st.checkbox("Yes, delete the endpoint")
        if st.button("🗑️ Delete endpoint", disabled=not sure):
            try:
                msg = serving.delete_endpoint(settings)
                st.session_state.pop("endpoint_status", None)
                monitoring.log_activity(settings.mode, "Endpoint deleted", msg)
                st.success(msg)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Delete failed: {exc}")


def render():
    settings = get_settings()
    page_header("Model Registry",
                "Register models (Unity Catalog in cloud mode), manage versions and deploy.")
    runs = load_runs(settings)
    if runs.empty:
        st.info("No runs yet. Train models first.")
    else:
        _register_section(settings, runs)
    st.divider()
    versions = _versions_section(settings)
    st.divider()
    _deploy_section(settings, versions)
