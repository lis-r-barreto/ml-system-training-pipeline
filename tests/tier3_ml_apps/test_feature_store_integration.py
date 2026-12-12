"""Integration tests for consuming ml-system-feature-pipeline's Feast store in training."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from financial_feature_store.adapters.feast_store import FeastFeatureStore
from financial_feature_store.core.contracts import (
    CARD_WINDOW_AGGS_CONTRACT,
    CREDIT_APPLICATIONS_CONTRACT,
    CUSTOMER_PROFILES_CONTRACT,
)
from financial_feature_store.domains import FeatureDomain, FeatureStoreType

from financial_training_pipeline.adapters.mlflow_registry import MlflowModelRegistry
from financial_training_pipeline.training.pipeline import run_stage1_training

pytest.importorskip("lightgbm")

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _populate_feast_store(repo_path: Path, data_dir: Path, num_customers: int = 160) -> None:
    store = FeastFeatureStore(repo_path=repo_path, data_dir=data_dir)
    rng = np.random.default_rng(19)
    base_time = datetime(2026, 1, 1, tzinfo=UTC)

    home = rng.choice(["RENT", "MORTGAGE", "OWN", "OTHER"], size=num_customers)
    income = rng.normal(80000, 20000, size=num_customers).clip(25000, 160000)
    profiles = pd.DataFrame(
        {
            "customer_id": [f"cust-{i}" for i in range(num_customers)],
            "event_timestamp": base_time,
            "age_years": rng.integers(22, 60, size=num_customers),
            "income_annual": income,
            "employment_years": rng.integers(0, 30, size=num_customers).astype(float),
            "home_ownership": home,
            "tenure_months": rng.integers(0, 120, size=num_customers),
            "num_active_cards": rng.integers(1, 5, size=num_customers),
        }
    )

    aggs = pd.DataFrame(
        {
            "cc_num": [f"card-{i}" for i in range(num_customers)],
            "customer_id": [f"cust-{i}" for i in range(num_customers)],
            "event_timestamp": base_time,
            "tx_amount_mavg_7d": rng.uniform(50.0, 500.0, size=num_customers),
            "tx_amount_mstd_7d": rng.uniform(5.0, 100.0, size=num_customers),
            "tx_count_24h": rng.integers(0, 10, size=num_customers),
            "tx_count_7d": rng.integers(1, 50, size=num_customers),
            "loc_delta_mavg_7d": rng.uniform(0.0, 20.0, size=num_customers),
        }
    )

    app_count = num_customers * 2
    cust_indices = rng.integers(0, num_customers, size=app_count)
    incomes_for_apps = income[cust_indices]
    loan_amounts = rng.normal(300000, 150000, size=app_count).clip(50000, 800000)
    dti_ratios = np.clip(
        0.15 + (loan_amounts / 1_000_000) + rng.normal(0, 0.05, app_count), 0.05, 0.9
    )
    default_prob = np.clip(
        0.10 + (60000 - incomes_for_apps) / 100000 + (dti_ratios - 0.3) * 0.8,
        0.02,
        0.95,
    )
    default_labels = (rng.random(app_count) < default_prob).astype(int)

    apps = pd.DataFrame(
        {
            "application_id": [f"app-{i}" for i in range(app_count)],
            "customer_id": [f"cust-{idx}" for idx in cust_indices],
            "event_timestamp": [
                base_time + timedelta(days=int(d)) for d in rng.integers(1, 90, size=app_count)
            ],
            "loan_amount": loan_amounts,
            "loan_term_months": rng.choice([12, 24, 36, 60], size=app_count),
            "dti_ratio": dti_ratios,
            "existing_delinquencies": rng.integers(0, 4, size=app_count),
            "utilization_ratio": rng.uniform(0.05, 0.95, size=app_count),
            "pub_rec_flag": rng.integers(0, 2, size=app_count),
            "default_label": default_labels,
        }
    )

    store.write_feature_group(
        "customer_profiles", profiles, schema_hash=CUSTOMER_PROFILES_CONTRACT.schema_hash()
    )
    store.write_feature_group(
        "card_window_aggs", aggs, schema_hash=CARD_WINDOW_AGGS_CONTRACT.schema_hash()
    )
    store.write_feature_group(
        "credit_applications", apps, schema_hash=CREDIT_APPLICATIONS_CONTRACT.schema_hash()
    )


def test_read_only_feast_store_raises_when_unpopulated(tmp_path: Path) -> None:
    repo_path = tmp_path / "feature_repo"
    data_dir = repo_path / "data"
    with pytest.raises(FileNotFoundError, match="ml-system-feature-pipeline"):
        FeastFeatureStore(
            repo_path=repo_path,
            data_dir=data_dir,
            apply_on_init=False,
            read_only=True,
        )


@pytest.mark.parametrize(
    ("store_type", "domain", "expected_model"),
    [
        ("batch", "credit", "credit_risk_batch"),
        ("batch", "fraud", "fraud_batch"),
        ("batch", "churn", "churn_batch"),
        ("real_time", "fraud", "fraud_online"),
    ],
)
def test_training_consumes_feast_store_and_registers_mlflow_champion(
    tmp_path: Path,
    store_type: FeatureStoreType,
    domain: FeatureDomain,
    expected_model: str,
) -> None:
    repo_path = tmp_path / "feature_repo"
    data_dir = repo_path / "data"
    _populate_feast_store(repo_path, data_dir)

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').resolve()}"
    artifact_dir = tmp_path / "models"

    result = run_stage1_training(
        repo_path=repo_path,
        data_dir=data_dir,
        artifact_dir=artifact_dir,
        store_type=store_type,
        domain=domain,
        mlflow_tracking_uri=tracking_uri,
        mlflow_experiment="test_training_integration",
        executor="local_docker",
    )

    assert result.model_name == expected_model
    assert result.store_type == store_type
    assert result.domain == domain
    assert result.rows_used > 0
    assert result.challenger_registered is True
    assert result.registry_backend == "mlflow"

    registry = MlflowModelRegistry(
        tracking_uri=tracking_uri,
        experiment_name="test_training_integration",
    )
    if result.promoted:
        champion = registry.get_champion(expected_model)
        assert champion is not None
        assert champion.version == result.champion_version
        assert champion.executor == "local_docker"


def test_docker_files_configure_mlflow_and_external_feast_volume() -> None:
    compose = (_REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    dockerfile = (_REPO_ROOT / "docker" / "Dockerfile.train").read_text(encoding="utf-8")

    assert "ghcr.io/mlflow/mlflow" in compose
    assert "ml-system-feature-pipeline_feast_data" in compose
    assert "feast_data:/app/feature_repo/data:ro" in compose
    assert "MLFLOW_TRACKING_URI: http://mlflow:5000" in compose
    assert "financial_training_pipeline.training.pipeline" in dockerfile
