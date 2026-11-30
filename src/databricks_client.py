"""
databricks_client.py - Small helpers around the official Databricks SDK.

Every function here talks to a REAL Databricks workspace. They are only used
in Databricks Connected Mode and raise an error if the call fails, so the app
never pretends that a cloud operation worked.
"""

import time
from functools import lru_cache

from src.config import Settings


def get_workspace_client(settings: Settings):
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.config import Config

    if not settings.has_credentials:
        raise RuntimeError("DATABRICKS_HOST and DATABRICKS_TOKEN are not set.")
    config = Config(
        host=settings.databricks_host,
        token=settings.databricks_token,
        auth_type="pat",
        http_timeout_seconds=30,   # fail fast instead of hanging
        retry_timeout_seconds=20,  # on a wrong URL / no network
    )
    return WorkspaceClient(config=config)


@lru_cache(maxsize=8)
def _user_name(host: str, token: str) -> str:
    settings = Settings(databricks_host=host, databricks_token=token)
    return get_workspace_client(settings).current_user.me().user_name


_recent_failures = {}  # (host, token) -> (time, error message)


def current_user_name(settings: Settings) -> str:
    """Signed-in user. A failed sign-in is remembered for 60 seconds so the
    app does not wait for the same timeout again on every page."""
    key = (settings.databricks_host, settings.databricks_token)
    failed = _recent_failures.get(key)
    if failed and time.time() - failed[0] < 60:
        raise RuntimeError(f"Databricks not reachable (cached for 60 s): {failed[1]}")
    try:
        return _user_name(*key)
    except Exception as exc:  # noqa: BLE001
        _recent_failures[key] = (time.time(), str(exc)[:200])
        raise


def test_connection(settings: Settings) -> dict:
    """Run real checks against the workspace and report each one.

    Returns {"ok": bool, "checks": [(name, passed, message), ...]}
    """
    checks = []

    try:
        w = get_workspace_client(settings)
        me = w.current_user.me()
        checks.append(("Authentication", True, f"Signed in as {me.user_name}"))
    except Exception as exc:  # noqa: BLE001
        checks.append(("Authentication", False, str(exc)[:300]))
        return {"ok": False, "checks": checks}

    try:
        w.catalogs.get(settings.uc_catalog)
        checks.append(("Unity Catalog catalog", True, f"Catalog '{settings.uc_catalog}' found"))
    except Exception as exc:  # noqa: BLE001
        checks.append(("Unity Catalog catalog", False, str(exc)[:300]))

    try:
        w.schemas.get(f"{settings.uc_catalog}.{settings.uc_schema}")
        checks.append(("Unity Catalog schema", True,
                       f"Schema '{settings.uc_catalog}.{settings.uc_schema}' found"))
    except Exception as exc:  # noqa: BLE001
        checks.append(("Unity Catalog schema", False,
                       f"{str(exc)[:200]} -> run scripts/setup_databricks.py to create it"))

    try:
        import mlflow

        from src.tracking import configure_mlflow

        exp_id = configure_mlflow(settings)
        exp = mlflow.get_experiment(exp_id)
        checks.append(("MLflow experiment", True, f"{exp.name} (id {exp_id})"))
    except Exception as exc:  # noqa: BLE001
        checks.append(("MLflow experiment", False, str(exc)[:300]))

    try:
        endpoints = [e.name for e in w.serving_endpoints.list()]
        checks.append(("Model Serving API", True, f"{len(endpoints)} endpoint(s) visible"))
    except Exception as exc:  # noqa: BLE001
        checks.append(("Model Serving API", False, str(exc)[:300]))

    ok = all(passed for _, passed, _ in checks)
    return {"ok": ok, "checks": checks}


def ensure_schema(settings: Settings) -> str:
    """Create the Unity Catalog schema if it does not exist yet."""
    from databricks.sdk.errors import NotFound

    w = get_workspace_client(settings)
    full = f"{settings.uc_catalog}.{settings.uc_schema}"
    try:
        w.schemas.get(full)
        return f"Schema {full} already exists"
    except NotFound:
        w.schemas.create(name=settings.uc_schema, catalog_name=settings.uc_catalog,
                         comment="Created by Databricks ML Lifecycle Manager")
        return f"Created schema {full}"
