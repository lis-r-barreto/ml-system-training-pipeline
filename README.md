# ML System Training Pipeline

Containerized, domain-oriented Banking Model Training Pipeline (**LightGBM -> ONNX**) that consumes unencoded features from `ml-system-feature-pipeline` (**Feast**) and registers validated models in **MLflow** (`@challenger`, `@champion`, `@previous`).

## Domain & Model Matrix

Mirrors `ml-system-feature-pipeline` across `store_type` (`batch` vs `real_time`) and `domain` (`credit`, `fraud`, `churn`):

| Store Type | Domain | Model Name | Target | Reference Use Case |
| :--- | :--- | :--- | :--- | :--- |
| `batch` | `credit` | `credit_risk_batch` | `default_label` | `batch-ai-systems/credit_scores,loan_approval` |
| `batch` | `fraud` | `fraud_batch` | `fraud_label` | `batch-ai-systems/fraud_batch` |
| `batch` | `churn` | `churn_batch` | `churn_label` | `batch-ai-systems/churn` |
| `real_time` | `fraud` | `fraud_online` | `fraud_label` | `real-time-ai-systems/fraud_online` |

## Shared Package (Zero Duplication)

This repository depends directly on `financial-feature-store` (`../ml-system-feature-pipeline`) for Feature Group contracts, `FeatureStore` ports, `DOMAIN_REGISTRY`, and `FeastFeatureStore` (`read_only=True`).

## GitFlow Branching Model

- `main`: Long-lived production branch.
- `develop`: Long-lived integration branch.
- `feature/<kebab-case-description>`: Exclusive local development branches cut from `develop`.

## Docker Usage (Training & MLflow)

```bash
# Start MLflow Model Registry (http://localhost:5000)
make mlflow

# Run default training case (batch / credit -> credit_risk_batch)
make train

# Run any specific domain case
FEATURE_STORE_TYPE=batch FEATURE_DOMAIN=fraud make train
FEATURE_STORE_TYPE=batch FEATURE_DOMAIN=churn make train
FEATURE_STORE_TYPE=real_time FEATURE_DOMAIN=fraud make train

# Run all 4 training cases
make train-all

# Tear down containers
make down
```

## Local Quality Gates

```bash
make install
make check
```
