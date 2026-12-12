"""Backward-compatible re-exports of TabularPreprocessor from core."""

from financial_training_pipeline.core.preprocessor import (
    DEFAULT_EXCLUDED_COLUMNS,
    PreprocessorBundle,
    TabularPreprocessor,
)

__all__ = ["DEFAULT_EXCLUDED_COLUMNS", "PreprocessorBundle", "TabularPreprocessor"]
