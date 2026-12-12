"""Domain-oriented training registry aligned with financial-feature-store."""

from financial_training_pipeline.domains.registry import (
    TRAINING_DOMAIN_REGISTRY,
    TrainingDomainSpec,
    list_training_domain_specs,
    resolve_training_domain_spec,
)

__all__ = [
    "TRAINING_DOMAIN_REGISTRY",
    "TrainingDomainSpec",
    "list_training_domain_specs",
    "resolve_training_domain_spec",
]
