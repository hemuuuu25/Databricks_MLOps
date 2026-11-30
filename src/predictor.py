"""
predictor.py - Makes predictions from three possible sources:

  "registry"  -> a registered model version, loaded inside this app
                 (local registry in Local mode, Unity Catalog in Databricks mode)
  "run"       -> the model saved in a single MLflow run, loaded inside this app
  "endpoint"  -> a Databricks Model Serving endpoint (real REST call to the cloud)
"""

import time

import mlflow
import mlflow.sklearn
import pandas as pd

from src.config import Settings
from src.data_utils import prepare_features, to_json_records
from src.tracking import configure_mlflow, load_feature_schema

_model_cache = {}


def load_model(settings: Settings, model_uri: str):
    configure_mlflow(settings)
    key = (mlflow.get_tracking_uri(), model_uri)
    if key not in _model_cache:
        _model_cache[key] = mlflow.sklearn.load_model(model_uri)
    return _model_cache[key]


def model_uri_for(settings: Settings, source: dict) -> str:
    if source["kind"] == "registry":
        return f"models:/{settings.registered_model_full_name}/{source['version']}"
    return f"runs:/{source['run_id']}/model"


def predict(settings: Settings, source: dict, raw: pd.DataFrame) -> tuple:
    """Return (results dataframe, latency in ms). Input columns are kept and
    'prediction' (+ 'confidence' where available) is added."""
    schema = load_feature_schema(settings, source["run_id"])
    X = prepare_features(raw, schema)

    if source["kind"] == "endpoint":
        from src.serving import query_endpoint

        records = to_json_records(X)
        start = time.perf_counter()
        predictions = query_endpoint(settings, records)
        latency = (time.perf_counter() - start) * 1000
        results = raw.copy()
        results["prediction"] = [str(p) for p in predictions]
        return results, latency

    model = load_model(settings, model_uri_for(settings, source))
    start = time.perf_counter()
    predictions = model.predict(X)
    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = model.predict_proba(X).max(axis=1)
    latency = (time.perf_counter() - start) * 1000

    results = raw.copy()
    results["prediction"] = [str(p) for p in predictions]
    if confidence is not None:
        results["confidence"] = confidence.round(4)
    return results, latency
