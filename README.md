# ML System Training Pipeline

Containerized, domain-oriented Banking Model Training Pipeline (**LightGBM -> ONNX**) that consumes unencoded features from `ml-system-feature-pipeline` (**Feast**), logs runs/models/traces to **MLflow**, and provides per-domain validation notebooks in **JupyterLab**.

## Documentation & Architecture

- **Architecture Decision Record:** [ADR-001: Domain-Oriented Training Pipeline Architecture](docs/adr/ADR-001-domain-oriented-training-pipeline.md)
- **Step-by-Step Tutorial:** [Reproduction Tutorial (Docker + Feast + MLflow + JupyterLab)](docs/tutorial.md)

## Domain & Model Matrix

Mirrors `ml-system-feature-pipeline` across `store_type` (`batch` vs `real_time`) and `domain` (`credit`, `fraud`, `churn`):

| Store Type | Domain | Model Name | Target | Notebook | Reference Use Case |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `batch` | `credit` | `credit_risk_batch` | `default_label` | `01_batch_credit_training.ipynb` | `batch-ai-systems/credit_scores,loan_approval` |
| `batch` | `fraud` | `fraud_batch` | `fraud_label` | `02_batch_fraud_training.ipynb` | `batch-ai-systems/fraud_batch` |
| `batch` | `churn` | `churn_batch` | `churn_label` | `03_batch_churn_training.ipynb` | `batch-ai-systems/churn` |
| `real_time` | `fraud` | `fraud_online` | `fraud_label` | `04_realtime_fraud_training.ipynb` | `real-time-ai-systems/fraud_online` |

## Demo & Screenshots

- **Video Demo:** [docs/media/demo.mp4](docs/media/demo.mp4)

### MLflow Training Runs (`http://localhost:5000`)
![MLflow Training Runs](docs/media/mlflow-runs.png)

### MLflow Model Registry (`http://localhost:5000/#/models`)
![MLflow Model Registry](docs/media/mlflow-registry.png)

### MLflow Execution Traces
![MLflow Traces](docs/media/mlflow-traces.png)

### JupyterLab Per-Training Notebooks (`http://localhost:8888`)
![JupyterLab Notebook](docs/media/jupyter-notebook.png)

## Shared Package (Zero Duplication)

This repository depends directly on `financial-feature-store` (`../ml-system-feature-pipeline`) for Feature Group contracts, `FeatureStore` ports, `DOMAIN_REGISTRY`, and `FeastFeatureStore` (`read_only=True`).

## GitFlow Branching Model

- `main`: Long-lived production branch.
- `develop`: Long-lived integration branch.
- `feature/<kebab-case-description>`: Exclusive local development branches cut from `develop`.

## Docker Usage (MLflow, Training & JupyterLab)

```bash
# Start MLflow Model Registry (http://localhost:5000)
make mlflow

# Run all 4 training cases in Docker
make train-all

# Or run a single domain case
FEATURE_STORE_TYPE=batch FEATURE_DOMAIN=credit make train

# Start JupyterLab (http://localhost:8888)
make notebook

# Tear down containers
make down
```

## Local Quality Gates

```bash
make install
make check
```
