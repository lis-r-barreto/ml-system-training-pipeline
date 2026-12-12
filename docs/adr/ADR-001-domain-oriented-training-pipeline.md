# ADR-001: Domain-Oriented Training Pipeline Architecture (FTI + Feast + MLflow)

- **Status:** Accepted
- **Date:** 2026-12-12
- **Reference:** *From MLOps to ML Systems with Feature/Training/Inference Pipelines* (Hopsworks)

## Context

We are building a standalone, containerized **Financial Training Pipeline** repository (`ml-system-training-pipeline`) focused exclusively on the **Training Pipeline (T)** layer of the Hopsworks FTI architecture, consuming features from `ml-system-feature-pipeline` and registering validated models in **MLflow**.

According to the Hopsworks FTI architecture:
1. Training pipelines are developed, tested, and operated independently from Feature (F) and Inference (I) pipelines, reading unencoded point-in-time consistent snapshots from the **Feature Store** and writing versioned models to a **Model Registry**.
2. Feature encoding/scaling belongs in Training (fit solely on the training split) and is persisted alongside the model artifact so Inference applies identical transformations without training-serving skew.
3. Models must pass automated performance, parity, value-skew, and cohort fairness gates before promotion, and model versions must be linked to `feature_view_version` and `feature_schema_hash`.

## Decision

1. **Zero-Duplication Integration with `ml-system-feature-pipeline`:**
   - `ml-system-training-pipeline` depends directly on `financial-feature-store` (`../ml-system-feature-pipeline`) for Feature Group contracts (`core/contracts.py`), `FeatureStore` ports (`ports/feature_store.py`), `DOMAIN_REGISTRY` (`domains/registry.py`), and `FeastFeatureStore`.
   - `FeastFeatureStore(..., read_only=True, apply_on_init=False)` mounts the shared `ml-system-feature-pipeline_feast_data` Docker volume read-only (`:ro`) and uses an ephemeral local registry so `FileSource` paths resolve cleanly across containers.

2. **Domain & Store-Type Parity (`src/financial_training_pipeline/domains/registry.py`):**
   - Mirrors all 4 `(store_type, domain)` cases from `ml-system-feature-pipeline`:
     - `batch` / `credit` → `credit_risk_batch` (`default_label`)
     - `batch` / `fraud` → `fraud_batch` (`fraud_label`)
     - `batch` / `churn` → `churn_batch` (`churn_label`)
     - `real_time` / `fraud` → `fraud_online` (`fraud_label`)

3. **Containerized Training (LightGBM → ONNX) & MLflow 3 Observability:**
   - All training executes in Docker (`docker/Dockerfile.train`), fitting `TabularPreprocessor` on the temporal train split, training `LGBMClassifier`, exporting to **ONNX**, and evaluating quality, ONNX parity, value-skew, and cohort fairness (`income_tier`, `home_ownership`) gates.
   - `MlflowModelRegistry` logs descriptive run names, parameters, metrics, boolean gate flags, model/version descriptions, `validation_report.json`, native `LoggedModel`s (`mlflow.lightgbm.log_model`), `@mlflow.trace` step spans, and manages `@challenger` / `@champion` / `@previous` aliases.

4. **Interactive Validation via Dockerized JupyterLab:**
   - A dedicated `jupyter` service (`docker/Dockerfile.jupyter`) mounts `./notebooks`, `feast_data:ro`, and `model_artifacts:ro`, providing one notebook per training case (`01`–`04`) plus an end-to-end validation notebook.

## Consequences

- **Positive:**
  - Strict FTI boundary with zero contract/adapter duplication across repositories.
  - Full MLflow 3 observability across Runs, LoggedModels, Traces, and Model Registry aliases.
  - Reproducible Docker execution (`make mlflow`, `make train-all`, `make notebook`).
- **Trade-offs:**
  - Docker builds require `../ml-system-feature-pipeline` via Compose `additional_contexts: feature_store`.
