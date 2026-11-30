"""
One-time Databricks setup + connectivity check.

What it does (all REAL API calls, nothing is simulated):
  1. Authenticates with DATABRICKS_HOST / DATABRICKS_TOKEN from .env
  2. Checks the Unity Catalog catalog (default: "workspace")
  3. Creates the schema (default: "ml_lifecycle") if it is missing
  4. Creates / opens the MLflow experiment in your workspace
  5. Lists Model Serving endpoints to confirm API access

Run:  python scripts/setup_databricks.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATABRICKS, load_settings  # noqa: E402
from src.databricks_client import ensure_schema, test_connection  # noqa: E402


def main() -> int:
    settings = load_settings()
    if not settings.has_credentials:
        print("❌ DATABRICKS_HOST and DATABRICKS_TOKEN are not set in .env")
        print("   Copy .env.example to .env and fill them in (see README, section 6).")
        return 1
    settings.mode = DATABRICKS
    print(f"Workspace: {settings.databricks_host}")
    print(f"Token:     {settings.masked_token()}\n")

    try:
        print("Schema:   ", ensure_schema(settings))
    except Exception as exc:  # noqa: BLE001
        print("Schema:    could not create ->", exc)

    result = test_connection(settings)
    for name, passed, message in result["checks"]:
        print(f"{'✅' if passed else '❌'} {name}: {message}")

    if result["ok"]:
        print(f"\nAll checks passed. Models will be registered as "
              f"{settings.registered_model_full_name}")
        return 0
    print("\nSome checks failed - see messages above and README troubleshooting.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
