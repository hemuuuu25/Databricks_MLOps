# 🧱 Databricks ML Lifecycle Manager

**Topic:** Databricks Managed MLOps · **Subject:** DevOps practical · **Type:** Streamlit application

A Streamlit dashboard that covers the whole machine-learning lifecycle:
**data → training → experiment tracking → comparison → model registry → deployment → predictions → monitoring**.
It uses **MLflow** for tracking, **Unity Catalog** for the model registry and **Databricks Model Serving** for deployment, with **Git, GitHub and GitHub Actions** for CI/CD.

The app has **two modes**, and the UI always shows which one is active:

| | 💻 Local Demo Mode | ☁️ Databricks Connected Mode |
|---|---|---|
| Needs credentials? | No | Workspace URL + personal access token |
| Experiment tracking | MLflow → `mlflow.db` (SQLite) on your PC | Databricks-managed MLflow (workspace experiment) |
| Model registry | Local MLflow registry (`mlflow.db`) | **Unity Catalog**: `workspace.ml_lifecycle.churn_classifier` |
| Deployment | Model loaded inside the app (optional `mlflow models serve`) | **Databricks Model Serving** endpoint (serverless CPU) |
| Predictions | In-process | In-process **or** HTTPS calls to the serving endpoint |

> **Honesty rule:** the app never simulates a cloud operation. Every Databricks action is a real API call. If one fails, the app shows the error. Local operations are always labelled as local.

---

## 1. Project objective

Show how **managed MLOps** works on Databricks. A model is trained, every experiment is tracked, the best model is versioned and governed in a registry, it is deployed as a REST endpoint and used for predictions, and its usage is monitored. Every code change is tested automatically by a CI pipeline.

## 2. Architecture

```
                         ┌──────────────────────────── Streamlit UI (app.py + views/) ───────────────────────────┐
                         │ Dashboard │ Datasets │ Training │ Experiments │ Comparison │ Registry │ Predict │ Monitor │ Settings │
                         └───────────────────────────────────────────┬──────────────────────────────────────────┘
                                                                     │ calls
                ┌────────────────────────────────── Python backend (src/) ───────────────────────────────────┐
                │ config.py      → reads .env, chooses LOCAL or DATABRICKS mode                               │
                │ data_utils.py  → CSV loading, missing values, statistics, feature schema                    │
                │ trainer.py     → scikit-learn pipelines (LR / RF / DT) + MLflow logging                     │
                │ tracking.py    → MLflow tracking URI, experiments, runs                                     │
                │ registry.py    → register versions, aliases (@champion)                                     │
                │ serving.py     → Databricks Model Serving: deploy, status, query, delete                   │
                │ predictor.py   → predictions from registry / run / endpoint                                 │
                │ monitoring.py  → activity + prediction logs (count, latency, versions)                      │
                └───────────────┬─────────────────────────────────────────────────────┬────────────────────┘
                     LOCAL mode │                                                     │ DATABRICKS mode (HTTPS + token)
                 ┌──────────────▼──────────────┐              ┌───────────────────────▼─────────────────────────────┐
                 │ mlflow.db (runs + registry) │              │ Databricks workspace (Free Edition)                  │
                 │ mlartifacts/ (models)       │              │  • Managed MLflow experiment  /Users/<you>/...        │
                 │ data/logs/*.csv             │              │  • Unity Catalog  workspace.ml_lifecycle.<model>     │
                 └─────────────────────────────┘              │  • Model Serving endpoint  ml-lifecycle-endpoint      │
                                                              └──────────────────────────────────────────────────────┘
   GitHub repo ──push──► GitHub Actions: install deps → flake8 → pytest (Ubuntu + Windows, Py 3.11/3.12) → pipeline run
                                         → optional real Databricks connectivity check (repo secrets)
```

### The ML model

Each model is a single scikit-learn **Pipeline**:

```
numeric columns     → SimpleImputer(median) → StandardScaler ┐
categorical columns → SimpleImputer("missing") → OneHotEncoder ┴→ ColumnTransformer → Classifier
```

The preprocessing is inside the saved model, so the model accepts **raw** data. Databricks Model Serving can therefore serve it without any custom code. Every model is logged with a **signature** (input/output schema), which Unity Catalog requires.

## 3. Technology stack

| Layer | Tool |
|---|---|
| Frontend | Streamlit (multipage navigation), Plotly charts |
| Backend | Python 3.11–3.13 |
| ML | scikit-learn, pandas, NumPy |
| Experiment tracking | MLflow (local SQLite or Databricks-managed) |
| Model registry | Unity Catalog (cloud) / MLflow registry (local) |
| Deployment | Databricks Model Serving (serverless CPU, scale-to-zero) |
| Cloud SDK | `databricks-sdk` (official Databricks Python SDK) |
| Config | python-dotenv (`.env`) |
| Version control / CI | Git, GitHub, GitHub Actions |
| Tests | pytest + Streamlit `AppTest` |
| Container (optional) | Docker |

## 4. Folder structure

```
Databricks_MLOps_Project/
├── app.py                      # Streamlit entry point + sidebar navigation
├── views/                      # one file per page (UI only)
│   ├── common.py               # shared helpers (mode badge, cards, cached runs)
│   ├── dashboard.py  datasets.py  training.py  experiments.py  comparison.py
│   └── registry_page.py  predictions.py  monitoring.py  settings_page.py
├── src/                        # backend logic (no Streamlit code)
│   ├── config.py  data_utils.py  trainer.py  tracking.py
│   └── registry.py  serving.py  predictor.py  monitoring.py  databricks_client.py
├── scripts/
│   ├── generate_sample_data.py # recreates the sample CSV
│   ├── setup_databricks.py     # creates UC schema + experiment, checks connectivity
│   └── run_pipeline.py         # whole lifecycle from the command line (+ --deploy)
├── tests/                      # 43 automated tests
├── data/sample/customer_churn.csv
├── screenshots/                # screenshots of the working app
├── .github/workflows/ci.yml    # GitHub Actions pipeline
├── .streamlit/config.toml      # theme
├── requirements.txt  .env.example  .gitignore  pytest.ini
└── Dockerfile  .dockerignore
```

## 5. Application modules

| # | Page | What you can do |
|---|---|---|
| 1 | **Dashboard** | Totals for experiment runs, datasets, trained models, best accuracy and registered versions. Best-score chart, prediction stats, recent activity. |
| 2 | **Dataset Management** | Upload a CSV or pick a saved one. Preview it, see the missing-value table and chart, statistics and histograms. Choose the target and features, view the class distribution, then click **Use this dataset**. |
| 3 | **Model Training** | Choose any of Logistic Regression, Random Forest and Decision Tree. Set the test size, random state and each model's parameters. Every model becomes one MLflow run. You get a results table, a metric chart and confusion matrices. |
| 4 | **Experiment Tracking** | Filter and browse all runs. For each run you see its parameters, metrics, tags, artifacts and confusion matrix, plus a link to the run in Databricks (cloud mode). |
| 5 | **Model Comparison** | Grouped bar chart, radar chart and a score-vs-training-time chart. A highlighted table and an automatic "best model" pick. |
| 6 | **Model Registry** | Register the best run (Unity Catalog in cloud mode), list its versions, and set aliases such as `@champion`. Deploy, check status or delete the Model Serving endpoint. |
| 7 | **Predictions** | Choose a source: the serving endpoint, a registered version or a run. Make a single prediction with an auto-generated form, or a batch prediction from an uploaded CSV, then download the results as CSV. |
| 8 | **Monitoring** | Prediction count, request count, average and P95 latency, latest model version. Charts of latency, volume, predictions per version and class distribution. Full history with download and clear options. |
| 9 | **Settings** | Switch mode, enter the workspace URL and token, experiment path, catalog, schema, model and endpoint names. Apply for this session or save to `.env`. **Test connection** and **Create UC schema** buttons. |

## 6. Setup on Windows (PowerShell) — exact commands

### 6.1 Check the prerequisites
```powershell
python --version      # needs 3.11, 3.12 or 3.13  (install from python.org, tick "Add to PATH")
git --version         # install from git-scm.com if missing
```

### 6.2 Put the project in place
Unzip `Databricks_MLOps_Project.zip` so the folder is `D:\Databricks_MLOps_Project`, then:
```powershell
cd D:\Databricks_MLOps_Project
```

### 6.3 Create and activate the virtual environment, then install
```powershell
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass   # allows Activate.ps1 in this window only
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

### 6.4 Run the tests
```powershell
python -m pytest
```
Expected result: **42 passed, 1 skipped**. The skipped test is the real Databricks check, which only runs when credentials are set.

### 6.5 Run the app (Local Demo Mode)
```powershell
streamlit run app.py
```
Open http://localhost:8501. Demo order: **Dataset Management → Use this dataset → Model Training → Experiment Tracking → Model Comparison → Model Registry → Predictions → Monitoring**.

Optional extras:
```powershell
python scripts\run_pipeline.py --mode local                         # whole lifecycle without UI
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000       # the official MLflow UI for local runs
```

## 7. Databricks configuration (Connected Mode)

### 7.1 Create a free workspace
1. Sign up for **Databricks Free Edition** at https://www.databricks.com/learn/free-edition.
2. After you log in, copy the browser URL up to `.cloud.databricks.com`. This is your **DATABRICKS_HOST**, for example `https://dbc-a1b2c3d4-e5f6.cloud.databricks.com`.

### 7.2 Create a personal access token
Click your profile (top right), then **Settings → Developer → Access tokens → Generate new token**. Name it `ml-lifecycle-manager`, choose a lifetime (for example 90 days) and copy it. This is your **DATABRICKS_TOKEN**.

### 7.3 Put the credentials in `.env` (never in code)
```powershell
notepad .env
```
```
APP_MODE=auto
DATABRICKS_HOST=https://dbc-xxxxxxxx-xxxx.cloud.databricks.com
DATABRICKS_TOKEN=dapi................................
UC_CATALOG=workspace
UC_SCHEMA=ml_lifecycle
MODEL_NAME=churn_classifier
SERVING_ENDPOINT_NAME=ml-lifecycle-endpoint
```
`.env` is listed in `.gitignore`, so the token never reaches GitHub. You can also enter the credentials on the **Settings** page.

### 7.4 Create the schema and experiment, and verify access
```powershell
python scripts\setup_databricks.py
```
This makes real API calls. It creates the schema `workspace.ml_lifecycle` if it is missing, creates the MLflow experiment `/Users/<your-email>/ml-lifecycle-manager`, and checks authentication, the catalog, the schema and Model Serving access. Each check prints ✅ or ❌.

### 7.5 Run the app connected to Databricks
```powershell
streamlit run app.py
```
The badge now shows **☁️ Databricks Connected Mode**. Repeat the demo. Then check that everything really exists in the workspace:

| In the app | Where to see it in Databricks |
|---|---|
| Train models | **Experiments** (left menu) → `ml-lifecycle-manager` → 3 runs with params, metrics, models |
| Register model | **Catalog** → `workspace` → `ml_lifecycle` → **Models** → `churn_classifier` (versions + `@champion`) |
| Deploy | **Serving** → `ml-lifecycle-endpoint` (wait for **Ready**, usually 5–20 min) |
| Predict with "☁️ Databricks Serving endpoint" | Serving → endpoint → **Metrics** / request count |

Or run the whole cloud pipeline from the terminal:
```powershell
python scripts\run_pipeline.py --mode databricks --deploy --wait
```

### 7.6 Free Edition limitations (what to tell the examiner)
- Free Edition has a **small number of model serving endpoints**, **no GPU** and **no provisioned throughput**. The app uses one *Small* CPU endpoint with **scale-to-zero**. After idling, the first request may take a minute while the endpoint wakes up.
- Creating or updating an endpoint takes **several minutes**. Use **Check status** and don't expect it to be instant.
- The default catalog is **`workspace`**. Creating new catalogs may not be allowed, so the app only creates a **schema**.
- Free Edition is for non-commercial learning, has no SLA, and inactive accounts may be deleted.
- Delete the endpoint (**Model Registry → Delete endpoint**) when you are done, to free the slot.

## 8. MLflow workflow

1. `configure_mlflow()` sets the tracking URI: `sqlite:///mlflow.db` locally, or `databricks` with registry URI `databricks-uc`.
2. For each model: `mlflow.start_run()` → `log_params` (hyper-parameters, test size, rows) → `log_metrics` (accuracy, precision, recall, F1, ROC-AUC, training time) → `log_dict` (feature schema, confusion matrix) → `log_text` (classification report) → `log_figure` (confusion-matrix chart) → `mlflow.sklearn.log_model(..., signature, input_example)`.
3. Tags record `model_type`, `dataset`, `target` and `execution_mode`, so runs can be filtered.
4. The Experiments and Comparison pages read everything back with `mlflow.search_runs()`.

## 9. Model registration and deployment

- `mlflow.register_model("runs:/<run_id>/model", name)` creates a new **version**. In cloud mode the name is the 3-level Unity Catalog name `catalog.schema.model`.
- The alias **`@champion`** marks the version to use (`models:/<name>@champion`). Unity Catalog uses aliases instead of the old "Staging/Production" stages.
- Deployment uses the Databricks SDK: `serving_endpoints.create()` (or `update_config()` for a new version) with `ServedEntityInput(entity_name, entity_version, workload_size="Small", scale_to_zero_enabled=True)`.
- Predictions call `serving_endpoints.query(name, dataframe_records=[...])`. This is the same as `POST <host>/serving-endpoints/<name>/invocations`.

## 10. CI/CD with Git, GitHub and GitHub Actions

### Push to GitHub
Create an **empty** repository on github.com named `databricks-ml-lifecycle-manager` (no README). Then run:
```powershell
cd D:\Databricks_MLOps_Project
git init
git add .
git commit -m "Databricks ML Lifecycle Manager - initial version"
git branch -M main
git remote add origin https://github.com/<your-username>/databricks-ml-lifecycle-manager.git
git push -u origin main
```
Check that `.env` was **not** pushed: `git ls-files | Select-String ".env"` should list only `.env.example`.

### What the workflow (`.github/workflows/ci.yml`) does
On every push or pull request, on **Ubuntu and Windows** with **Python 3.11 and 3.12**:
1. Checks out the code and installs `requirements.txt`.
2. Lints with flake8 (syntax errors and undefined names).
3. Validates the project (compiles all files, checks the sample data and config files).
4. Runs `pytest`: data, training, MLflow tracking, registry, predictions, monitoring, mode separation, and every Streamlit page.
5. Runs the full lifecycle pipeline in local mode.

There is also an optional **Databricks connectivity** job. Add the repository secrets `DATABRICKS_HOST` and `DATABRICKS_TOKEN` (*Settings → Secrets and variables → Actions*) and the job runs `scripts/setup_databricks.py` against your real workspace. Without the secrets it skips cleanly.

See the results in the **Actions** tab of the repository.

## 11. Docker (optional)
```powershell
docker build -t ml-lifecycle-manager .
docker run -p 8501:8501 --env-file .env ml-lifecycle-manager
```

## 12. Testing summary

| Test file | What it checks |
|---|---|
| `test_data_utils.py` | CSV loading, bad files, missing values, statistics, target and feature detection, preprocessing types |
| `test_lifecycle.py` | All 3 models train; runs, params, metrics and artifacts in MLflow; register, versions and aliases; single and batch predictions; JSON nulls as sent to serving; monitoring logs |
| `test_config_and_modes.py` | Auto mode selection, token masking, `.env` saving. Databricks mode without credentials **fails loudly**. Serving refuses local mode. A real Databricks test runs only when credentials exist. |
| `test_app_pages.py` | All 9 pages render with no errors, both empty and after training. The **Train** button trains 3 models. |

## 13. Screenshots

Screenshots of the working app (Local Demo Mode) are in `screenshots/`:
`01_dashboard_empty`, `02_dataset_preview`, `03_dataset_missing_values`, `04_dataset_target_selected`, `05_training_results`, `06_experiment_tracking`, `07_model_comparison`, `08_model_registry`, `09_prediction_single`, `10_prediction_batch`, `11_monitoring`, `12_settings`, `13_dashboard_after_workflow`.

> Add your own Databricks screenshots (Experiments page, Catalog → Models, Serving endpoint) after running Connected Mode with your workspace.

## 14. Sample dataset

`data/sample/customer_churn.csv` is a synthetic telecom churn dataset: 1,000 rows, 9 features plus an ID column, target `churn` (0/1). It has about 3% missing values in four columns, so missing-value handling can be demonstrated. You can regenerate it with `python scripts/generate_sample_data.py`.

## 15. Troubleshooting

| Problem | Fix |
|---|---|
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |
| `401 / Invalid access token` | Generate a new token. Check that `DATABRICKS_HOST` starts with `https://` and has no `/` at the end. |
| `Schema ... does not exist` on register | Run `python scripts\setup_databricks.py`, or use **Settings → Create Unity Catalog schema**. |
| `PERMISSION_DENIED` on register | You need `USE CATALOG`, `USE SCHEMA` and `CREATE MODEL` on the schema. Free Edition owners have these on `workspace`. |
| Endpoint stuck "NOT_READY" | Normal for the first 5–20 minutes. Use **Check status** and open the endpoint in Databricks to see build logs. |
| Endpoint limit reached | Delete an unused endpoint (Free Edition allows only a few). |
| Port 8501 busy | `streamlit run app.py --server.port 8502` |
| Start fresh locally | Stop the app, delete `mlflow.db`, the `mlartifacts\` folder and `data\logs\*.csv`. |
