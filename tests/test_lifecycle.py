"""End-to-end lifecycle tests in Local Demo Mode:
train 3 models -> MLflow runs -> register -> alias -> predict -> monitor."""

import json

import mlflow.pyfunc
import pandas as pd
import pytest

from src import monitoring, predictor, registry
from src.data_utils import default_feature_columns, prepare_features, to_json_records
from src.tracking import get_run_details, get_runs, load_feature_schema
from src.trainer import DEFAULT_PARAMS, MODEL_TYPES, train_and_log


@pytest.fixture
def trained(local_env, sample_df):
    features = default_feature_columns(sample_df, "churn")
    results = train_and_log(sample_df, "churn", features, MODEL_TYPES, DEFAULT_PARAMS,
                            local_env, "customer_churn.csv")
    return local_env, results


def test_all_three_models_train(trained):
    _, results = trained
    assert [r["model_type"] for r in results] == MODEL_TYPES
    for r in results:
        for metric in ("accuracy", "precision", "recall", "f1_score", "roc_auc"):
            assert 0.0 <= r[metric] <= 1.0
        assert r["accuracy"] > 0.7  # the sample data is learnable


def test_runs_are_tracked_in_mlflow(trained):
    settings, results = trained
    runs = get_runs(settings)
    assert len(runs) == 3
    assert set(runs["model_type"]) == set(MODEL_TYPES)
    details = get_run_details(settings, results[0]["run_id"])
    assert "model_type" in details["params"]
    assert "accuracy" in details["metrics"]
    for artifact in ("feature_schema.json", "confusion_matrix.json"):
        assert artifact in details["artifacts"]
    # MLflow 3 stores the model as a "LoggedModel" linked to the run
    assert mlflow.pyfunc.load_model(f"runs:/{results[0]['run_id']}/model") is not None
    assert details["tags"]["execution_mode"] == "local"


def test_register_alias_and_versions(trained):
    settings, results = trained
    best = max(results, key=lambda r: r["f1_score"])
    info = registry.register_model(settings, best["run_id"], set_champion=True)
    assert info["version"] == "1" or info["version"] == 1
    registry.register_model(settings, results[0]["run_id"], set_champion=False)
    versions = registry.list_versions(settings)
    assert len(versions) == 2
    champion_row = versions[versions["aliases"].str.contains("champion")]
    assert champion_row["run_id"].iloc[0] == best["run_id"]

    registry.set_alias(settings, 2, "champion")
    versions = registry.list_versions(settings)
    assert versions[versions["version"] == 2]["aliases"].iloc[0] == "champion"


def test_single_and_batch_predictions(trained, sample_df):
    settings, results = trained
    run_id = results[0]["run_id"]
    registry.register_model(settings, run_id)
    source = {"kind": "registry", "version": 1, "run_id": run_id, "model": "test_model"}

    single = sample_df.drop(columns=["churn"]).head(1)
    out, latency = predictor.predict(settings, source, single)
    assert out["prediction"].iloc[0] in {"0", "1"}
    assert 0.5 <= out["confidence"].iloc[0] <= 1.0
    assert latency >= 0

    batch = sample_df.head(40)  # extra columns (churn, customer_id) are ignored
    out, _ = predictor.predict(settings, {**source, "kind": "run"}, batch)
    assert len(out) == 40 and "prediction" in out


def test_model_handles_missing_and_json_nulls(trained, sample_df):
    """Same payload shape that Databricks Model Serving receives."""
    settings, results = trained
    run_id = results[0]["run_id"]
    schema = load_feature_schema(settings, run_id)
    raw = sample_df.head(3).copy()
    raw.loc[0, "contract_type"] = None
    raw.loc[1, "age"] = None
    records = json.loads(json.dumps(to_json_records(prepare_features(raw, schema))))
    model = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")
    predictions = model.predict(pd.DataFrame(records))
    assert len(predictions) == 3


def test_prediction_monitoring(trained, sample_df):
    settings, results = trained
    source = {"kind": "run", "version": "run", "run_id": results[0]["run_id"], "model": "lr"}
    batch = sample_df.head(10)
    out, latency = predictor.predict(settings, source, batch)
    monitoring.log_predictions(out, batch, request_type="batch", mode="local",
                               source="run", model="lr", model_version="run",
                               latency_ms=latency)
    log = monitoring.read_predictions()
    summary = monitoring.prediction_summary(log)
    assert summary["total"] == 10 and summary["requests"] == 1
    monitoring.clear_predictions()
    assert monitoring.read_predictions().empty


def test_activity_log(local_env):
    monitoring.log_activity("local", "Test action", "details")
    activity = monitoring.read_activity()
    assert activity.iloc[0]["action"] == "Test action"
