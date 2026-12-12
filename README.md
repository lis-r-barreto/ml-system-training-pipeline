# ML System Training Pipeline

Containerized Banking Model Training Pipeline (**LightGBM -> ONNX**) that consumes point-in-time features from the **Feast Feature Store** (`ml-system-feature-pipeline`) and registers validated models in **MLflow** (`@challenger`, `@champion`, `@previous`).

## GitFlow Branching Model

- `main`: Long-lived production branch.
- `develop`: Long-lived integration branch.
- `feature/<kebab-case-description>`: Exclusive local development branches cut from `develop`.

## Integration with `ml-system-feature-pipeline`

This repository consumes the Feast Offline Feature Store populated by `ml-system-feature-pipeline`:

1. In `../ml-system-feature-pipeline`, run feature ingestion to populate the shared `ml-system-feature-pipeline_feast_data` Docker volume:
   ```bash
   make -C ../ml-system-feature-pipeline feature
   ```
2. In this repository, `docker-compose.yml` mounts `ml-system-feature-pipeline_feast_data` (configurable via `FEAST_DATA_VOLUME`) read-only at `/app/feature_repo/data`.
3. `TrainingPipeline` reads `customer_profiles`, `card_window_aggs`, and `credit_applications` via `FeastFeatureStore(..., read_only=True, apply_on_init=False)`, performs point-in-time backward joins, runs value-skew/fairness/ONNX-parity gates, and registers the model bundle in MLflow (`http://mlflow:5000`).

## Docker Usage (Training & MLflow)

```bash
# Start MLflow Model Registry (http://localhost:5000)
make mlflow

# Run containerized training (LightGBM -> ONNX + MLflow registration)
make train

# Tear down containers
make down
```

## Local Quality Gates

```bash
make install
make check
```
