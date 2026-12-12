# ML System Training Pipeline

Containerized Banking Model Training Pipeline (LightGBM -> ONNX) consuming features from **Feast** (`ml-system-feature-pipeline`) and registering models in **MLflow**.

## GitFlow Branching Model

- `main`: Production-ready branch.
- `develop`: Integration branch.
- `feature/<kebab-case-description>`: Exclusive local development branches cut from `develop`.
