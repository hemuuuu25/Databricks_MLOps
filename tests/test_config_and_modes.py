"""Tests for settings and the Local / Databricks mode separation.

The integration test at the bottom runs ONLY when real Databricks
credentials are present (DATABRICKS_HOST + DATABRICKS_TOKEN); otherwise it
is skipped - it is never faked.
"""

import os

import pytest

from src import config
from src.tracking import configure_mlflow


def test_auto_mode_is_local_without_credentials(local_env):
    assert local_env.mode == config.LOCAL
    assert local_env.registered_model_full_name == "test_model"


def test_auto_mode_is_databricks_with_credentials(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / "missing.env")
    monkeypatch.setenv("DATABRICKS_HOST", "dbc-123.cloud.databricks.com/")
    monkeypatch.setenv("DATABRICKS_TOKEN", "dapiTEST1234567890")
    monkeypatch.delenv("APP_MODE", raising=False)
    s = config.load_settings()
    assert s.mode == config.DATABRICKS
    assert s.databricks_host == "https://dbc-123.cloud.databricks.com"
    assert s.registered_model_full_name == "workspace.ml_lifecycle.churn_classifier"
    assert "TEST1234567890" not in s.masked_token()
    assert "TEST1234567890" not in str(s.to_dict())


def test_app_mode_override(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / "missing.env")
    monkeypatch.setenv("DATABRICKS_HOST", "https://x.cloud.databricks.com")
    monkeypatch.setenv("DATABRICKS_TOKEN", "abc")
    monkeypatch.setenv("APP_MODE", "local")
    assert config.load_settings().mode == config.LOCAL


def test_databricks_mode_without_credentials_fails_loudly(local_env):
    local_env.mode = config.DATABRICKS
    with pytest.raises(RuntimeError):
        configure_mlflow(local_env)


def test_serving_refuses_local_mode(local_env):
    from src.serving import deploy_model

    with pytest.raises(RuntimeError):
        deploy_model(local_env, 1)


def test_save_to_env_file(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    monkeypatch.setattr(config, "ENV_FILE", env_file)
    config.save_to_env_file({"UC_SCHEMA": "abc", "MODEL_NAME": "m"})
    text = env_file.read_text()
    assert "UC_SCHEMA=abc" in text and "MODEL_NAME=m" in text


@pytest.mark.skipif(
    not (os.getenv("DATABRICKS_HOST") and os.getenv("DATABRICKS_TOKEN")),
    reason="No Databricks credentials - integration test skipped (not faked).",
)
def test_real_databricks_connection():
    from src.databricks_client import test_connection

    settings = config.load_settings()
    settings.mode = config.DATABRICKS
    result = test_connection(settings)
    auth = result["checks"][0]
    assert auth[1], auth[2]
