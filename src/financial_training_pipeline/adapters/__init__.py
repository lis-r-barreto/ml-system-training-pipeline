"""Concrete adapters implementing ModelRegistry ports."""

from __future__ import annotations

from financial_training_pipeline.adapters.in_memory_model_registry import InMemoryModelRegistry
from financial_training_pipeline.adapters.mlflow_registry import MlflowModelRegistry

__all__ = [
    "InMemoryModelRegistry",
    "MlflowModelRegistry",
]
