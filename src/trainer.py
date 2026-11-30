"""
trainer.py - Builds, trains and evaluates the three models and logs
everything (parameters, metrics, artifacts and the model) to MLflow.

Each model is a scikit-learn Pipeline:
    numeric columns     -> fill missing with median -> standard scaling
    categorical columns -> fill missing with "missing" -> one-hot encoding
    -> classifier

Because the preprocessing is inside the pipeline, the saved model accepts
raw data. That is what makes Databricks Model Serving work without any
extra code.
"""

import inspect
import time

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import plotly.express as px
from mlflow.models.signature import ModelSignature
from mlflow.types.schema import ColSpec, Schema
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from src.config import Settings
from src.data_utils import clean_training_data, numeric_and_categorical
from src.tracking import configure_mlflow

MODEL_TYPES = ["Logistic Regression", "Random Forest", "Decision Tree"]

DEFAULT_PARAMS = {
    "Logistic Regression": {"C": 1.0, "max_iter": 500, "solver": "lbfgs"},
    "Random Forest": {"n_estimators": 100, "max_depth": 8, "min_samples_split": 2},
    "Decision Tree": {"max_depth": 6, "criterion": "gini", "min_samples_split": 2},
}


def make_classifier(model_type: str, params: dict, random_state: int):
    if model_type == "Logistic Regression":
        return LogisticRegression(C=float(params["C"]), max_iter=int(params["max_iter"]),
                                  solver=params.get("solver", "lbfgs"))
    if model_type == "Random Forest":
        return RandomForestClassifier(
            n_estimators=int(params["n_estimators"]),
            max_depth=None if not params["max_depth"] else int(params["max_depth"]),
            min_samples_split=int(params["min_samples_split"]),
            random_state=random_state, n_jobs=-1,
        )
    if model_type == "Decision Tree":
        return DecisionTreeClassifier(
            max_depth=None if not params["max_depth"] else int(params["max_depth"]),
            criterion=params.get("criterion", "gini"),
            min_samples_split=int(params["min_samples_split"]),
            random_state=random_state,
        )
    raise ValueError(f"Unknown model type: {model_type}")


def build_pipeline(model_type: str, params: dict, schema: dict, random_state: int = 42):
    numeric_cols, categorical_cols = numeric_and_categorical(schema)

    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_steps = Pipeline([
        # two imputers: one for NaN and one for None (JSON null from the API)
        ("impute_nan", SimpleImputer(strategy="constant", fill_value="missing")),
        ("impute_none", SimpleImputer(missing_values=None, strategy="constant",
                                      fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    transformers = []
    if numeric_cols:
        transformers.append(("num", numeric_steps, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_steps, categorical_cols))

    preprocess = ColumnTransformer(transformers)
    return Pipeline([("preprocess", preprocess),
                     ("model", make_classifier(model_type, params, random_state))])


def build_signature(schema: dict) -> ModelSignature:
    """Model signature = description of inputs/outputs. Unity Catalog requires it.
    Inputs are optional (required=False) so missing values are allowed."""
    inputs = []
    for col in schema["features"]:
        col_type = "double" if col in schema["numeric"] else "string"
        inputs.append(ColSpec(col_type, col, required=False))
    return ModelSignature(inputs=Schema(inputs), outputs=Schema([ColSpec("string")]))


def trusted_types(pipeline) -> list:
    """MLflow saves scikit-learn models with 'skops' (a safe format). skops asks
    us to confirm extra object types inside the model; these come from our own
    pipeline, so we list and trust them."""
    import skops.io as sio

    return sio.get_untrusted_types(data=sio.dumps(pipeline))


def evaluate(model, X_test: pd.DataFrame, y_test: pd.Series) -> tuple:
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1_score": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }
    labels = sorted(y_test.unique().tolist())
    if len(labels) == 2 and hasattr(model, "predict_proba"):
        positive = model.classes_[1]
        proba = model.predict_proba(X_test)[:, 1]
        metrics["roc_auc"] = roc_auc_score((y_test == positive).astype(int), proba)
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    report = classification_report(y_test, y_pred, zero_division=0)
    return metrics, {"labels": labels, "matrix": cm.tolist()}, report


def confusion_figure(confusion: dict, title: str = "Confusion matrix"):
    fig = px.imshow(
        np.array(confusion["matrix"]),
        x=[f"Pred {c}" for c in confusion["labels"]],
        y=[f"True {c}" for c in confusion["labels"]],
        text_auto=True, color_continuous_scale="Blues", title=title,
    )
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def train_and_log(df: pd.DataFrame, target: str, features: list, model_types: list,
                  params_by_model: dict, settings: Settings, dataset_name: str,
                  test_size: float = 0.2, random_state: int = 42, progress=None) -> list:
    """Train every selected model, log one MLflow run per model, return results."""
    X, y, schema = clean_training_data(df, features, target)
    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    experiment_id = configure_mlflow(settings)
    signature = build_signature(schema)
    example = X_train.dropna().head(3)
    if example.empty:
        example = X_train.head(3)

    results = []
    for i, model_type in enumerate(model_types):
        if progress:
            progress(i, len(model_types), f"Training {model_type}...")
        params = params_by_model.get(model_type, DEFAULT_PARAMS[model_type])
        pipeline = build_pipeline(model_type, params, schema, random_state)

        with mlflow.start_run(run_name=f"{model_type} | {dataset_name}") as run:
            start = time.perf_counter()
            pipeline.fit(X_train, y_train)
            train_time = time.perf_counter() - start

            metrics, confusion, report = evaluate(pipeline, X_test, y_test)
            metrics["training_time_sec"] = train_time

            mlflow.set_tags({
                "model_type": model_type, "dataset": dataset_name, "target": target,
                "execution_mode": settings.mode, "app": "databricks-ml-lifecycle-manager",
            })
            mlflow.log_params({**params, "model_type": model_type, "test_size": test_size,
                               "random_state": random_state, "n_features": len(features),
                               "train_rows": len(X_train), "test_rows": len(X_test)})
            mlflow.log_metrics(metrics)
            mlflow.log_dict(schema, "feature_schema.json")
            mlflow.log_dict(confusion, "confusion_matrix.json")
            mlflow.log_text(report, "classification_report.txt")
            mlflow.log_figure(confusion_figure(confusion, f"{model_type} confusion matrix"),
                              "confusion_matrix.html")
            extra = {}
            if "skops_trusted_types" in inspect.signature(mlflow.sklearn.log_model).parameters:
                extra["skops_trusted_types"] = trusted_types(pipeline)
            mlflow.sklearn.log_model(pipeline, name="model", signature=signature,
                                     input_example=example, **extra)

            results.append({"run_id": run.info.run_id, "model_type": model_type,
                            **{k: round(v, 4) for k, v in metrics.items()},
                            "experiment_id": experiment_id, "confusion": confusion})
    if progress:
        progress(len(model_types), len(model_types), "Done")
    return results
