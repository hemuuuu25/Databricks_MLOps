"""Smoke tests: every Streamlit page renders without an exception,
both on an empty project and after a full train/register cycle."""

import pytest
from streamlit.testing.v1 import AppTest

from src import registry
from src.data_utils import default_feature_columns
from src.trainer import DEFAULT_PARAMS, MODEL_TYPES, train_and_log

PAGES = ["dashboard", "datasets", "training", "experiments", "comparison",
         "registry_page", "predictions", "monitoring", "settings_page"]


def _run_page(page: str, settings, df=None):
    script = f"""
from views import {page}
{page}.render()
"""
    at = AppTest.from_string(script, default_timeout=120)
    at.session_state["settings"] = settings
    if df is not None:
        at.session_state["active_df"] = df
        at.session_state["active_name"] = "customer_churn.csv"
        at.session_state["active_target"] = "churn"
        at.session_state["active_features"] = default_feature_columns(df, "churn")
    at.run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_pages_render_on_empty_project(page, local_env):
    at = _run_page(page, local_env)
    assert not at.exception, at.exception


@pytest.mark.parametrize("page", PAGES)
def test_pages_render_after_training(page, local_env, sample_df):
    features = default_feature_columns(sample_df, "churn")
    results = train_and_log(sample_df, "churn", features, MODEL_TYPES, DEFAULT_PARAMS,
                            local_env, "customer_churn.csv")
    registry.register_model(local_env, results[0]["run_id"])
    at = _run_page(page, local_env, sample_df)
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]


def test_training_button_trains_models(local_env, sample_df):
    at = _run_page("training", local_env, sample_df)
    train_button = [b for b in at.button if "Train" in b.label][0]
    train_button.click().run()
    assert not at.exception
    assert any("Trained 3 model" in s.value for s in at.success)
