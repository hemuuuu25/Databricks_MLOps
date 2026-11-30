"""
tracking.py - Connects MLflow to the right place and reads experiment runs.

Local Demo Mode      -> sqlite:///mlflow.db  (runs + model registry on disk)
Databricks Connected -> tracking URI "databricks" and registry URI
                        "databricks-uc" (Unity Catalog)
"""

import mlflow
import pandas as pd

from src.config import LOCAL_ARTIFACT_DIR, LOCAL_MLFLOW_DB, Settings, apply_databricks_env

_experiment_cache = {}


def local_tracking_uri() -> str:
    return f"sqlite:///{LOCAL_MLFLOW_DB.as_posix()}"


def databricks_experiment_name(settings: Settings) -> str:
    """Databricks experiments live at a workspace path such as
    /Users/<your-email>/ml-lifecycle-manager."""
    if settings.databricks_experiment_path:
        return settings.databricks_experiment_path
    from src.databricks_client import current_user_name

    return f"/Users/{current_user_name(settings)}/{settings.experiment_name}"


def configure_mlflow(settings: Settings) -> str:
    """Point MLflow at local storage or Databricks and return the experiment id."""
    if settings.is_databricks:
        if not settings.has_credentials:
            raise RuntimeError(
                "Databricks mode needs DATABRICKS_HOST and DATABRICKS_TOKEN. "
                "Add them on the Settings page or in the .env file."
            )
        apply_databricks_env(settings)
        # quick sign-in check first, so a wrong URL/token gives a clear error
        from src.databricks_client import current_user_name

        current_user_name(settings)
        mlflow.set_tracking_uri("databricks")
        mlflow.set_registry_uri("databricks-uc")
        cache_key = ("databricks", settings.databricks_host, settings.databricks_experiment_path,
                     settings.experiment_name)
        if cache_key not in _experiment_cache:
            name = databricks_experiment_name(settings)
            _experiment_cache[cache_key] = mlflow.set_experiment(name).experiment_id
        mlflow.set_experiment(experiment_id=_experiment_cache[cache_key])
        return _experiment_cache[cache_key]

    uri = local_tracking_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    name = settings.experiment_name
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=LOCAL_ARTIFACT_DIR.as_uri())
    return mlflow.set_experiment(name).experiment_id


def experiment_url(settings: Settings, experiment_id: str, run_id: str = "") -> str:
    """Link to the run inside the Databricks workspace UI (cloud mode only)."""
    if not settings.is_databricks:
        return ""
    url = f"{settings.databricks_host}/ml/experiments/{experiment_id}"
    return f"{url}/runs/{run_id}" if run_id else url


METRIC_COLUMNS = ["accuracy", "precision", "recall", "f1_score", "roc_auc", "training_time_sec"]


def get_runs(settings: Settings, max_results: int = 500) -> pd.DataFrame:
    """Return all finished runs of the experiment as a tidy dataframe."""
    experiment_id = configure_mlflow(settings)
    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        order_by=["attributes.start_time DESC"],
        max_results=max_results,
    )
    if runs.empty:
        return pd.DataFrame()

    tidy = pd.DataFrame(
        {
            "run_id": runs["run_id"],
            "run_name": runs.get("tags.mlflow.runName"),
            "model_type": runs.get("tags.model_type"),
            "dataset": runs.get("tags.dataset"),
            "target": runs.get("tags.target"),
            "mode": runs.get("tags.execution_mode"),
            "status": runs["status"],
            "start_time": pd.to_datetime(runs["start_time"]).dt.tz_localize(None),
        }
    )
    for metric in METRIC_COLUMNS:
        col = f"metrics.{metric}"
        tidy[metric] = runs[col].round(4) if col in runs else None
    # keep every logged parameter too (params.xxx columns)
    for col in runs.columns:
        if col.startswith("params."):
            tidy[col] = runs[col]
    tidy = tidy[tidy["status"] == "FINISHED"].reset_index(drop=True)
    return tidy


def get_run_details(settings: Settings, run_id: str) -> dict:
    configure_mlflow(settings)
    client = mlflow.tracking.MlflowClient()
    run = client.get_run(run_id)
    artifacts = [a.path for a in client.list_artifacts(run_id)]
    confusion = None
    try:
        confusion = mlflow.artifacts.load_dict(f"runs:/{run_id}/confusion_matrix.json")
    except Exception:
        pass
    return {
        "params": run.data.params,
        "metrics": run.data.metrics,
        "tags": {k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.")},
        "artifacts": artifacts,
        "confusion": confusion,
        "experiment_id": run.info.experiment_id,
    }


def load_feature_schema(settings: Settings, run_id: str) -> dict:
    configure_mlflow(settings)
    return mlflow.artifacts.load_dict(f"runs:/{run_id}/feature_schema.json")
