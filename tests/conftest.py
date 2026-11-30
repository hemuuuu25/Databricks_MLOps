"""Shared test fixtures.

Every test runs in Local Demo Mode with its own temporary MLflow database
and log files, so tests never touch your real data or Databricks.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config, monitoring, tracking  # noqa: E402
from src.data_utils import load_csv  # noqa: E402

SAMPLE_CSV = ROOT / "data" / "sample" / "customer_churn.csv"


@pytest.fixture
def local_env(tmp_path, monkeypatch):
    """Isolated local environment: temp MLflow DB, artifacts and logs."""
    for var in ("DATABRICKS_HOST", "DATABRICKS_TOKEN", "APP_MODE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / "missing.env")
    monkeypatch.setattr(tracking, "LOCAL_MLFLOW_DB", tmp_path / "mlflow.db")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    monkeypatch.setattr(tracking, "LOCAL_ARTIFACT_DIR", artifacts)
    monkeypatch.setattr(monitoring, "ACTIVITY_FILE", tmp_path / "activity.csv")
    monkeypatch.setattr(monitoring, "PREDICTION_FILE", tmp_path / "predictions.csv")
    settings = config.load_settings()
    settings.experiment_name = "test-experiment"
    settings.model_name = "test_model"
    return settings


@pytest.fixture
def sample_df():
    return load_csv(SAMPLE_CSV)
