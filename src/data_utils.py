"""
data_utils.py - Loading, analysing and preparing datasets.
"""

import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import SAMPLE_DIR, UPLOAD_DIR

# A column with more unique text values than this is treated as an ID / free
# text column and is not used as a feature by default.
MAX_CATEGORIES = 30


# ---------------------------------------------------------------------------
# Loading and saving
# ---------------------------------------------------------------------------
def load_csv(file_or_path) -> pd.DataFrame:
    """Read a CSV from a path or an uploaded file object."""
    df = pd.read_csv(file_or_path)
    if df.empty or df.shape[1] < 2:
        raise ValueError("The CSV must have at least 2 columns and 1 row.")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def safe_filename(name: str) -> str:
    stem = Path(name).stem
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_") or "dataset"
    return f"{stem}.csv"


def save_uploaded_dataset(df: pd.DataFrame, original_name: str) -> Path:
    """Store an uploaded dataset in data/uploads so it can be reused later."""
    path = UPLOAD_DIR / safe_filename(original_name)
    df.to_csv(path, index=False)
    return path


def list_datasets() -> dict:
    """Return {display name: path} for the sample and all uploaded datasets."""
    datasets = {}
    for path in sorted(SAMPLE_DIR.glob("*.csv")):
        datasets[f"[sample] {path.name}"] = path
    for path in sorted(UPLOAD_DIR.glob("*.csv")):
        datasets[f"[uploaded] {path.name}"] = path
    return datasets


def dataset_info(path: Path) -> dict:
    stat = path.stat()
    return {
        "file": path.name,
        "size_kb": round(stat.st_size / 1024, 1),
        "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
    }


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    report = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(t) for t in df.dtypes],
            "missing": df.isna().sum().values,
        }
    )
    report["missing_%"] = (report["missing"] / len(df) * 100).round(2)
    return report.sort_values("missing", ascending=False).reset_index(drop=True)


def summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    numeric = df.select_dtypes(include="number")
    if numeric.empty:
        return pd.DataFrame()
    return numeric.describe().T.round(3)


def guess_target_column(df: pd.DataFrame) -> str:
    """Pick a sensible default target: a column named like a label, else the last column."""
    for name in ["target", "label", "churn", "class", "y", "outcome"]:
        for col in df.columns:
            if col.lower() == name:
                return col
    return df.columns[-1]


def check_target(df: pd.DataFrame, target: str) -> list:
    """Return a list of human readable problems with the chosen target (empty = OK)."""
    problems = []
    y = df[target].dropna()
    n_classes = y.nunique()
    if n_classes < 2:
        problems.append("The target needs at least 2 different classes.")
    if n_classes > 20:
        problems.append(
            f"The target has {n_classes} unique values. This app does classification, "
            "so pick a column with a small number of classes."
        )
    counts = y.value_counts()
    if len(counts) and counts.min() < 2:
        problems.append("Every class needs at least 2 rows for a train/test split.")
    return problems


def default_feature_columns(df: pd.DataFrame, target: str) -> list:
    """All columns except the target and ID-like text columns."""
    features = []
    for col in df.columns:
        if col == target:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique() > MAX_CATEGORIES:
            continue  # probably an ID or free text
        features.append(col)
    return features


# ---------------------------------------------------------------------------
# Feature schema - describes the model inputs. It is saved with every MLflow
# run so the Predictions page can build an input form for any model.
# ---------------------------------------------------------------------------
def build_feature_schema(df: pd.DataFrame, features: list, target: str) -> dict:
    numeric, categorical = {}, {}
    for col in features:
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            clean = series.dropna()
            numeric[col] = {
                "min": float(clean.min()) if len(clean) else 0.0,
                "max": float(clean.max()) if len(clean) else 1.0,
                "median": float(clean.median()) if len(clean) else 0.0,
            }
        else:
            values = series.dropna().astype(str).value_counts().index.tolist()
            categorical[col] = values[:MAX_CATEGORIES]
    classes = sorted(df[target].dropna().astype(str).unique().tolist())
    return {
        "features": list(features),
        "numeric": numeric,
        "categorical": categorical,
        "target": target,
        "classes": classes,
    }


def prepare_features(df: pd.DataFrame, schema: dict) -> pd.DataFrame:
    """Put input data into exactly the shape the model expects:
    the right columns, numbers as float and categories as text."""
    missing_cols = [c for c in schema["features"] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Input data is missing columns: {missing_cols}")

    out = pd.DataFrame(index=df.index)
    for col in schema["features"]:
        if col in schema["numeric"]:
            out[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
        else:
            # text values; missing values become NaN (handled by the model's imputer)
            out[col] = df[col].map(lambda v: np.nan if pd.isna(v) else str(v)).astype(object)
    return out


def prepare_target(series: pd.Series) -> pd.Series:
    """Class labels are stored as text so numeric and text targets behave the same."""
    if pd.api.types.is_float_dtype(series) and (series.dropna() % 1 == 0).all():
        series = series.astype("Int64")
    return series.astype(str)


def clean_training_data(df: pd.DataFrame, features: list, target: str):
    """Drop rows without a target and return (X, y)."""
    data = df.dropna(subset=[target]).copy()
    schema = build_feature_schema(data, features, target)
    X = prepare_features(data, schema)
    y = prepare_target(data[target])
    return X, y, schema


def numeric_and_categorical(schema: dict):
    return list(schema["numeric"].keys()), list(schema["categorical"].keys())


def to_json_records(df: pd.DataFrame) -> list:
    """Convert a dataframe into JSON-safe records (NaN -> None)."""
    clean = df.astype(object).where(pd.notna(df), None)
    records = clean.to_dict(orient="records")
    for row in records:
        for key, value in row.items():
            if isinstance(value, (np.floating,)):
                row[key] = float(value)
            elif isinstance(value, (np.integer,)):
                row[key] = int(value)
    return records
