"""
monitoring.py - Simple CSV based logs for the dashboard and monitoring page.

  data/logs/activity.csv     -> "recent activity" (trained, registered, ...)
  data/logs/predictions.csv  -> one row per prediction (latency, model, ...)

These logs are written by this Streamlit app (client side) in both modes.
"""

import json
import uuid
from datetime import datetime

import pandas as pd

from src.config import LOG_DIR

ACTIVITY_FILE = LOG_DIR / "activity.csv"
PREDICTION_FILE = LOG_DIR / "predictions.csv"

PREDICTION_COLUMNS = [
    "timestamp", "request_id", "request_type", "mode", "source", "model",
    "model_version", "latency_ms", "rows_in_request", "prediction", "confidence", "input",
]


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _append(path, rows: list) -> None:
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


# ---------------------------------------------------------------------------
# Activity log
# ---------------------------------------------------------------------------
def log_activity(mode: str, action: str, details: str = "") -> None:
    _append(ACTIVITY_FILE, [{"timestamp": _now(), "mode": mode, "action": action,
                             "details": details}])


def read_activity(limit: int = 20) -> pd.DataFrame:
    if not ACTIVITY_FILE.exists():
        return pd.DataFrame(columns=["timestamp", "mode", "action", "details"])
    df = pd.read_csv(ACTIVITY_FILE)
    return df.iloc[::-1].head(limit).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Prediction log
# ---------------------------------------------------------------------------
def log_predictions(results: pd.DataFrame, inputs: pd.DataFrame, *, request_type: str,
                    mode: str, source: str, model: str, model_version: str,
                    latency_ms: float) -> str:
    request_id = uuid.uuid4().hex[:10]
    rows = []
    for i in range(len(results)):
        confidence = results["confidence"].iloc[i] if "confidence" in results else None
        rows.append(
            {
                "timestamp": _now(),
                "request_id": request_id,
                "request_type": request_type,
                "mode": mode,
                "source": source,
                "model": model,
                "model_version": str(model_version),
                "latency_ms": round(latency_ms, 2),
                "rows_in_request": len(results),
                "prediction": str(results["prediction"].iloc[i]),
                "confidence": None if pd.isna(confidence) else round(float(confidence), 4),
                "input": json.dumps(inputs.iloc[i].to_dict(), default=str)[:500],
            }
        )
    _append(PREDICTION_FILE, rows)
    return request_id


def read_predictions() -> pd.DataFrame:
    if not PREDICTION_FILE.exists():
        return pd.DataFrame(columns=PREDICTION_COLUMNS)
    df = pd.read_csv(PREDICTION_FILE, dtype={"model_version": str, "prediction": str})
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def prediction_summary(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"total": 0, "requests": 0, "avg_latency": 0.0, "p95_latency": 0.0,
                "latest_version": "-", "latest_model": "-"}
    per_request = df.drop_duplicates("request_id")
    latest = df.sort_values("timestamp").iloc[-1]
    return {
        "total": int(len(df)),
        "requests": int(len(per_request)),
        "avg_latency": round(float(per_request["latency_ms"].mean()), 1),
        "p95_latency": round(float(per_request["latency_ms"].quantile(0.95)), 1),
        "latest_version": str(latest["model_version"]),
        "latest_model": str(latest["model"]),
    }


def clear_predictions() -> None:
    if PREDICTION_FILE.exists():
        PREDICTION_FILE.unlink()
