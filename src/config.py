"""
config.py - All application settings in one place.

Settings are read from environment variables (loaded from the .env file
by python-dotenv). Nothing secret is ever hard-coded here.

The app runs in one of two modes:
  * "local"      -> Local Demo Mode. MLflow tracking + model registry are a
                    SQLite file inside this project. No Databricks needed.
  * "databricks" -> Databricks Connected Mode. MLflow tracking goes to the
                    Databricks workspace, models are registered in Unity
                    Catalog and can be deployed to Databricks Model Serving.
"""

import os
from dataclasses import dataclass, asdict
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Folder layout
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"

DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_DIR = DATA_DIR / "sample"
UPLOAD_DIR = DATA_DIR / "uploads"
LOG_DIR = DATA_DIR / "logs"

# Local MLflow storage (used only in Local Demo Mode)
LOCAL_MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
LOCAL_ARTIFACT_DIR = PROJECT_ROOT / "mlartifacts"

for folder in (UPLOAD_DIR, LOG_DIR, LOCAL_ARTIFACT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

# Silence an informational MLflow message that is not useful for this app
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
# Fail fast (instead of retrying for minutes) when Databricks is unreachable
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "60")

LOCAL = "local"
DATABRICKS = "databricks"


@dataclass
class Settings:
    """Holds every setting the app needs. Created by load_settings()."""

    mode: str = LOCAL                       # "local" or "databricks"
    databricks_host: str = ""               # e.g. https://dbc-xxxx.cloud.databricks.com
    databricks_token: str = ""              # personal access token (secret!)
    experiment_name: str = "ml-lifecycle-manager"   # local experiment name
    databricks_experiment_path: str = ""    # e.g. /Users/you@mail.com/ml-lifecycle-manager
    uc_catalog: str = "workspace"           # Unity Catalog catalog
    uc_schema: str = "ml_lifecycle"         # Unity Catalog schema
    model_name: str = "churn_classifier"    # registered model name
    serving_endpoint: str = "ml-lifecycle-endpoint"

    # ---- helpers ---------------------------------------------------------
    @property
    def is_databricks(self) -> bool:
        return self.mode == DATABRICKS

    @property
    def has_credentials(self) -> bool:
        return bool(self.databricks_host and self.databricks_token)

    @property
    def registered_model_full_name(self) -> str:
        """Unity Catalog needs a 3-level name: catalog.schema.model.
        The local registry just uses the plain model name."""
        if self.is_databricks:
            return f"{self.uc_catalog}.{self.uc_schema}.{self.model_name}"
        return self.model_name

    def masked_token(self) -> str:
        if not self.databricks_token:
            return "(not set)"
        return self.databricks_token[:4] + "*" * 8 + self.databricks_token[-2:]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["databricks_token"] = self.masked_token()  # never expose the secret
        return data


def _clean_host(host: str) -> str:
    host = (host or "").strip().rstrip("/")
    if host and not host.startswith("http"):
        host = "https://" + host
    return host


def load_settings() -> Settings:
    """Read settings from .env / environment variables."""
    load_dotenv(ENV_FILE, override=True)

    host = _clean_host(os.getenv("DATABRICKS_HOST", ""))
    token = os.getenv("DATABRICKS_TOKEN", "").strip()

    # APP_MODE can be: auto (default), local, databricks
    requested = os.getenv("APP_MODE", "auto").strip().lower()
    if requested == DATABRICKS:
        mode = DATABRICKS
    elif requested == LOCAL:
        mode = LOCAL
    else:  # auto: use Databricks only when credentials exist
        mode = DATABRICKS if (host and token) else LOCAL

    return Settings(
        mode=mode,
        databricks_host=host,
        databricks_token=token,
        experiment_name=os.getenv("MLFLOW_EXPERIMENT_NAME", "ml-lifecycle-manager"),
        databricks_experiment_path=os.getenv("DATABRICKS_EXPERIMENT_PATH", "").strip(),
        uc_catalog=os.getenv("UC_CATALOG", "workspace").strip(),
        uc_schema=os.getenv("UC_SCHEMA", "ml_lifecycle").strip(),
        model_name=os.getenv("MODEL_NAME", "churn_classifier").strip(),
        serving_endpoint=os.getenv("SERVING_ENDPOINT_NAME", "ml-lifecycle-endpoint").strip(),
    )


def apply_databricks_env(settings: Settings) -> None:
    """MLflow and the Databricks SDK read credentials from these
    environment variables, so we export them for the current process."""
    if settings.databricks_host:
        os.environ["DATABRICKS_HOST"] = settings.databricks_host
    if settings.databricks_token:
        os.environ["DATABRICKS_TOKEN"] = settings.databricks_token


def save_to_env_file(values: dict) -> None:
    """Write key=value pairs into the local .env file (git-ignored)."""
    from dotenv import set_key

    if not ENV_FILE.exists():
        ENV_FILE.write_text("", encoding="utf-8")
    for key, value in values.items():
        set_key(str(ENV_FILE), key, str(value), quote_mode="never")
