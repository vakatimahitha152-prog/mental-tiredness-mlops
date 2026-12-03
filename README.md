# 🧠 Mental Tiredness Score — End-to-End MLOps Pipeline

A reproducible MLOps system built on the **mental tiredness score prediction** dataset (15,000 rows, 17 features,
continuous target 0–77). It follows the structure of the Iris reference project — DVC pipeline, Optuna multi-model
search, champion selection, CI/CD quality gates, Dockerised Streamlit app, drift monitoring and scheduled retraining —
adapted from **classification to regression**.

## What changed vs. the Iris reference

| Iris project | This project | Why |
|---|---|---|
| Classification (accuracy) | **Regression** (R², RMSE, MAE) | target is a continuous score |
| 4 numeric features | **14 numeric + 3 categorical** (`mood`, `work_type`, `work_environment`) | Pipeline does imputation, scaling and one-hot encoding inside CV (no leakage) |
| Stratify by class | Stratify by **target quantile bins** | keeps train/test score distributions identical |
| SVM, KNN, GaussianNB … | **Ridge, KNN, DecisionTree, RandomForest, GradientBoosting, HistGradientBoosting** | regression equivalents |
| Overfit gap in accuracy % | Overfit gap = **train R² − val R² < 0.05** | |
| KS test only | **KS (numeric) + chi-square (categorical)** drift tests | mixed feature types |
| `iris.csv` ID column stripped | 3 derived features (`sleep_quality`, `deep_work_ratio`, `load_x_complexity`) in `src/utils.py`, shared by pipeline **and** app | no train/serve skew |

## Pipeline

```
data/raw → data_ingestion → data_preprocessing (dedup + stratified split) → feature_engineering
        → model_building (Optuna ×6 models, 5-fold CV, champion selection) → model_evaluation (quarantined test set)
```

Champion rules (`params.yaml → selection`): (1) train−val R² gap < 0.05, (2) finalists within 0.01 R² of the best,
(3) lowest `0.4·size + 0.3·train_time + 0.3·latency` wins → copied to `models/model.pkl`.

## Quickstart

```bash
python -m venv myenv && source myenv/bin/activate        # Windows: myenv\Scripts\activate
pip install -r requirements-dvc.txt                      # Python 3.11+

git init && dvc init                                     # one-time: DVC needs a git repo
git add . && git commit -m "initial commit"

dvc repro                    # runs the whole pipeline (skips unchanged stages)
dvc metrics show             # test R2 / RMSE / MAE
pytest tests/ -v             # run AFTER dvc repro (tests need the artifacts)
mlflow ui --backend-store-uri sqlite:///mlflow.db        # browse every Optuna trial
streamlit run app.py         # http://localhost:8501
```

Drift monitoring:

```bash
python src/monitor_drift.py --generate-sample-data   # healthy traffic  -> no alert
python src/monitor_drift.py --simulate-drift         # shifted traffic  -> reports/drift_alert.md
```

Docker:

```bash
docker build -t mental-tiredness-mlops .      # needs models/model.pkl from `dvc repro`
docker run -d -p 8501:8501 mental-tiredness-mlops
```

## Tuning knobs (`params.yaml`)

- `training.n_trials` — Optuna trials **per model** (default 15 for speed; use 40–60 for a thorough search).
- `selection.*` — overfit limit, tolerance, cost weights.
- `evaluation.min_test_r2` — CI gate (default 0.65; this dataset's ceiling is ≈ 0.76).
- `monitoring.*` — KS alpha, drift threshold, minimum rows.

## CI/CD

- `main.yaml` — on push/PR: `dvc repro` → `pytest` → quality gate → Docker build → container health-check → push to Docker Hub
  (set repo secrets `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`; skipped if absent).
- `scheduled_drift_retrain.yaml` — Mondays 00:00 UTC / manual: drift check → GitHub issue + optional webhook
  (`ALERT_WEBHOOK_URL`) → `dvc repro --force` → quality gate → commit refreshed reports.

## Production notes / limitations

- Inference logs are git-ignored. The scheduled workflow synthesises traffic as a **demo**; in real use, ship
  `inference_logs.csv` to S3/a database and fetch it in the "Prepare production traffic" step.
- Drift on inputs is detectable without labels, but **real retraining needs fresh labelled data**: append new labelled
  rows to `data/raw/` before `dvc repro`. The workflow's retrain step re-runs the pipeline on whatever data is present.
- Models are DVC outputs (not in git). Add a remote for sharing: `dvc remote add -d s3remote s3://bucket/dvcstore && dvc push`.
- A pickled model must be loaded with the same scikit-learn version that trained it. Once happy, pin versions
  (`pip freeze`) in `requirements.txt`.
- The target is a synthetic-looking score; treat the app as a demo, not a clinical tool.

## Layout

```
.github/workflows/   main.yaml, scheduled_drift_retrain.yaml
data/{raw,ingested,processed,monitoring}/
src/                 data_ingestion, data_preprocessing, feature_engineering, model_building,
                     model_evaluation, monitor_drift, quality_gate, utils
tests/               test_data, test_model, test_monitoring
app.py  Dockerfile  dvc.yaml  params.yaml  requirements.txt  requirements-dvc.txt
```
