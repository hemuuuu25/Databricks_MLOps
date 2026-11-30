"""Tests for dataset loading, analysis and preprocessing."""

import io

import numpy as np
import pandas as pd
import pytest

from src import data_utils as du


def test_sample_dataset_loads(sample_df):
    assert sample_df.shape == (1000, 11)
    assert "churn" in sample_df.columns


def test_missing_value_report(sample_df):
    report = du.missing_value_report(sample_df)
    assert set(report.columns) == {"column", "dtype", "missing", "missing_%"}
    assert report["missing"].sum() == sample_df.isna().sum().sum() > 0


def test_summary_statistics(sample_df):
    stats = du.summary_statistics(sample_df)
    assert "mean" in stats.columns
    assert "tenure_months" in stats.index


def test_guess_target_and_features(sample_df):
    assert du.guess_target_column(sample_df) == "churn"
    features = du.default_feature_columns(sample_df, "churn")
    assert "churn" not in features
    assert "customer_id" not in features  # ID column is skipped
    assert "contract_type" in features


def test_check_target_problems():
    df = pd.DataFrame({"a": [1, 2, 3, 4], "y": [1, 1, 1, 1]})
    assert du.check_target(df, "y")  # only one class -> problem
    df["y"] = [0, 1, 0, 1]
    assert du.check_target(df, "y") == []


def test_load_csv_from_upload_and_rejects_bad_file():
    good = io.StringIO("x,y\n1,0\n2,1\n")
    assert du.load_csv(good).shape == (2, 2)
    with pytest.raises(ValueError):
        du.load_csv(io.StringIO("only_one_column\n1\n"))


def test_prepare_features_types(sample_df):
    features = du.default_feature_columns(sample_df, "churn")
    X, y, schema = du.clean_training_data(sample_df, features, "churn")
    assert list(X.columns) == schema["features"]
    assert X["age"].dtype == np.float64
    assert X["contract_type"].dtype == object
    assert set(y.unique()) == {"0", "1"}
    assert schema["classes"] == ["0", "1"]


def test_prepare_features_missing_column(sample_df):
    features = du.default_feature_columns(sample_df, "churn")
    schema = du.build_feature_schema(sample_df, features, "churn")
    with pytest.raises(ValueError):
        du.prepare_features(sample_df.drop(columns=["age"]), schema)


def test_json_records_have_no_nan(sample_df):
    records = du.to_json_records(sample_df.head(50))
    for row in records:
        for value in row.values():
            assert not (isinstance(value, float) and np.isnan(value))


def test_safe_filename():
    assert du.safe_filename("my data (v2).csv") == "my_data_v2.csv"
