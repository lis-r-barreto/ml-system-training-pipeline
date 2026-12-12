"""Training Pipeline (T) package for FTI credit risk models."""

from __future__ import annotations

from typing import TYPE_CHECKING

from financial_training_pipeline.core.preprocessor import (
    DEFAULT_EXCLUDED_COLUMNS,
    PreprocessorBundle,
    TabularPreprocessor,
)
from financial_training_pipeline.training.gates import (
    CohortSliceMetrics,
    CreditRiskGateConfig,
    CreditRiskGateResult,
    ValueSkewConfig,
    ValueSkewFinding,
    ValueSkewReport,
    assign_income_tier,
    check_value_skew,
    evaluate_credit_risk_gate,
)

if TYPE_CHECKING:
    from financial_training_pipeline.training.pipeline import (
        TrainingPipeline,
        TrainingResult,
        run_stage1_training,
    )

__all__ = [
    "DEFAULT_EXCLUDED_COLUMNS",
    "CohortSliceMetrics",
    "CreditRiskGateConfig",
    "CreditRiskGateResult",
    "PreprocessorBundle",
    "TabularPreprocessor",
    "TrainingPipeline",
    "TrainingResult",
    "ValueSkewConfig",
    "ValueSkewFinding",
    "ValueSkewReport",
    "assign_income_tier",
    "check_value_skew",
    "evaluate_credit_risk_gate",
    "run_stage1_training",
]


def __getattr__(name: str) -> object:
    # Lazy-load training pipeline so preprocessor/gates imports never pull LightGBM/ONNX.
    if name in {"TrainingPipeline", "TrainingResult", "run_stage1_training"}:
        from financial_training_pipeline.training import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
