"""
Command-line version of the whole ML lifecycle (no UI needed):

    train 3 models -> log to MLflow -> register best -> @champion -> predict
    (optional) deploy to Databricks Model Serving and query the endpoint

Examples (PowerShell):
    python scripts/run_pipeline.py                     # mode from .env (auto)
    python scripts/run_pipeline.py --mode local        # force Local Demo Mode
    python scripts/run_pipeline.py --mode databricks   # force Databricks
    python scripts/run_pipeline.py --mode databricks --deploy --wait
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import predictor, registry  # noqa: E402
from src.config import SAMPLE_DIR, load_settings  # noqa: E402
from src.data_utils import default_feature_columns, load_csv  # noqa: E402
from src.trainer import DEFAULT_PARAMS, MODEL_TYPES, train_and_log  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["auto", "local", "databricks"], default="auto")
    parser.add_argument("--data", default=str(SAMPLE_DIR / "customer_churn.csv"))
    parser.add_argument("--target", default="churn")
    parser.add_argument("--deploy", action="store_true",
                        help="deploy the champion to Databricks Model Serving")
    parser.add_argument("--wait", action="store_true",
                        help="wait until the endpoint is READY and query it")
    args = parser.parse_args()

    settings = load_settings()
    if args.mode != "auto":
        settings.mode = args.mode
    print(f"Mode: {settings.mode.upper()}"
          + (f"  ({settings.databricks_host})" if settings.is_databricks else ""))

    df = load_csv(args.data)
    features = default_feature_columns(df, args.target)
    print(f"Dataset: {Path(args.data).name}  rows={len(df)}  features={len(features)}")

    results = train_and_log(df, args.target, features, MODEL_TYPES, DEFAULT_PARAMS,
                            settings, Path(args.data).name)
    print("\nModel                 accuracy  precision  recall   f1     run_id")
    for r in results:
        print(f"{r['model_type']:<20}  {r['accuracy']:.4f}    {r['precision']:.4f}    "
              f"{r['recall']:.4f}  {r['f1_score']:.4f}  {r['run_id']}")

    best = max(results, key=lambda r: r["f1_score"])
    info = registry.register_model(settings, best["run_id"], set_champion=True,
                                   description="Registered by scripts/run_pipeline.py")
    print(f"\nRegistered {info['name']} version {info['version']} (@champion) "
          f"-> best model: {best['model_type']}")

    source = {"kind": "registry", "version": info["version"], "run_id": best["run_id"],
              "model": info["name"]}
    sample = df.drop(columns=[args.target]).head(5)
    out, latency = predictor.predict(settings, source, sample)
    print(f"Predictions from registered model (in-process, {latency:.1f} ms): "
          f"{out['prediction'].tolist()}")

    if args.deploy:
        if not settings.is_databricks:
            print("--deploy needs Databricks Connected Mode. Skipping.")
            return 0
        from src import serving

        print("\n" + serving.deploy_model(settings, info["version"]))
        if args.wait:
            print("Waiting for the endpoint to become READY (can take 5-20 min)...")
            for _ in range(80):
                status = serving.endpoint_status(settings)
                served = status["served"][0] if status.get("served") else {}
                print(f"  ready={status.get('ready')} update={status.get('config_update')} "
                      f"version={served.get('version')} {served.get('state', '')}")
                if (status.get("ready") == "READY" and status.get("config_update") == "NOT_UPDATING"
                        and str(served.get("version")) == str(info["version"])):
                    break
                time.sleep(30)
            out, latency = predictor.predict(settings, {**source, "kind": "endpoint"}, sample)
            print(f"Predictions from Databricks Model Serving ({latency:.0f} ms): "
                  f"{out['prediction'].tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
