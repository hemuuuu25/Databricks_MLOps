"""
registry.py - Model registration and versioning.

Local Demo Mode      -> MLflow Model Registry inside mlflow.db (local)
Databricks Connected -> Unity Catalog model registry:
                        <catalog>.<schema>.<model_name>
Aliases (for example "champion") mark the version that should be used.
"""

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from src.config import Settings
from src.tracking import configure_mlflow

CHAMPION = "champion"


def register_model(settings: Settings, run_id: str, set_champion: bool = True,
                   description: str = "") -> dict:
    configure_mlflow(settings)
    name = settings.registered_model_full_name
    version = mlflow.register_model(f"runs:/{run_id}/model", name)
    client = MlflowClient()
    if description:
        client.update_model_version(name, version.version, description=description)
    run = client.get_run(run_id)
    for key in ("model_type", "dataset"):
        if key in run.data.tags:
            client.set_model_version_tag(name, version.version, key, run.data.tags[key])
    if set_champion:
        client.set_registered_model_alias(name, CHAMPION, version.version)
    return {"name": name, "version": version.version, "run_id": run_id,
            "champion": set_champion}


def list_versions(settings: Settings) -> pd.DataFrame:
    """All versions of the registered model (empty dataframe if none yet)."""
    configure_mlflow(settings)  # raises a clear error if Databricks is unreachable
    client = MlflowClient()
    name = settings.registered_model_full_name
    try:
        model = client.get_registered_model(name)
    except Exception:
        return pd.DataFrame()

    aliases_by_version = {}
    for alias, version in (model.aliases or {}).items():
        aliases_by_version.setdefault(str(version), []).append(alias)

    rows = []
    for mv in client.search_model_versions(f"name='{name}'"):
        rows.append({
            "version": int(mv.version),
            "aliases": ", ".join(aliases_by_version.get(str(mv.version), [])),
            "model_type": (mv.tags or {}).get("model_type", ""),
            "dataset": (mv.tags or {}).get("dataset", ""),
            "run_id": mv.run_id,
            "status": mv.status,
            "created": pd.to_datetime(mv.creation_timestamp, unit="ms"),
            "description": mv.description or "",
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("version", ascending=False).reset_index(drop=True)


def set_alias(settings: Settings, version: int, alias: str = CHAMPION) -> None:
    configure_mlflow(settings)
    MlflowClient().set_registered_model_alias(settings.registered_model_full_name,
                                              alias, str(version))


def delete_alias(settings: Settings, alias: str) -> None:
    configure_mlflow(settings)
    MlflowClient().delete_registered_model_alias(settings.registered_model_full_name, alias)


def get_version_run_id(settings: Settings, version) -> str:
    configure_mlflow(settings)
    mv = MlflowClient().get_model_version(settings.registered_model_full_name, str(version))
    return mv.run_id
