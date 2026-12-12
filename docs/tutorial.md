# Reproduction Tutorial: Financial Training Pipeline (Docker + Feast + MLflow + JupyterLab)

This tutorial walks through running a clean end-to-end execution of **ml-system-training-pipeline**, consuming features from **ml-system-feature-pipeline** (`Feast`), training all 4 domain models in Docker, and validating them in **MLflow** and **JupyterLab**.

## Prerequisites

- Docker & Docker Compose (`docker compose version`)
- `ml-system-feature-pipeline` cloned next to this repo (`../ml-system-feature-pipeline`) with its `ml-system-feature-pipeline_feast_data` volume populated:
  ```bash
  make -C ../ml-system-feature-pipeline feature
  ```

## 1. Clone and Checkout the Feature Branch

```bash
git clone https://github.com/lis-r-barreto/ml-system-training-pipeline.git
cd ml-system-training-pipeline
git checkout feature/migrate-training-pipeline
```

## 2. Clean Reset and Start MLflow

Remove any previous containers/volumes and start a fresh MLflow Model Registry:

```bash
docker compose --profile batch --profile explore down -v
make mlflow
```

## 3. Run All 4 Domain Training Cases in Docker

Execute all 4 `(store_type, domain)` training pipelines (`credit_risk_batch`, `fraud_batch`, `churn_batch`, `fraud_online`):

```bash
make train-all
```

Or run a single domain case:

```bash
FEATURE_STORE_TYPE=batch FEATURE_DOMAIN=credit make train
FEATURE_STORE_TYPE=batch FEATURE_DOMAIN=fraud make train
FEATURE_STORE_TYPE=batch FEATURE_DOMAIN=churn make train
FEATURE_STORE_TYPE=real_time FEATURE_DOMAIN=fraud make train
```

## 4. Start JupyterLab for Interactive Validation

```bash
make notebook
```

## 5. Access the UIs

1. **MLflow UI**: Open http://localhost:5000
   - **Experiments → `financial_training_pipeline`:**
     - **Runs:** Inspect descriptive run names, 17 parameters, 22 metrics, `flag_*` tags, and `bundle/` artifacts (`model.onnx`, `model.txt`, `preprocessor.joblib`, `validation_report.json`).
     - **Models:** Inspect the 4 MLflow 3 `LoggedModel` entries.
     - **Traces:** Inspect the step-by-step execution spans (`feast_point_in_time_join`, `value_skew_check`, `lightgbm_train_and_onnx_export`, `validation_gate`).
   - **Registered Models (`/#/models`):** Inspect `credit_risk_batch` (`@champion`), `fraud_batch`, `churn_batch`, and `fraud_online` (`@challenger`).

2. **JupyterLab**: Open http://localhost:8888
   - Open any of the per-training notebooks in `notebooks/`:
     - `01_batch_credit_training.ipynb`
     - `02_batch_fraud_training.ipynb`
     - `03_batch_churn_training.ipynb`
     - `04_realtime_fraud_training.ipynb`
     - `validate_models_and_features.ipynb`

## 6. Local Quality Gates (Optional)

```bash
make install
make check
```

## 7. Teardown

```bash
make down
```
