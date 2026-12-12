.PHONY: install lint format-check typecheck test check up down train train-all notebook mlflow clean

install:
	uv sync --extra train --extra dev

lint:
	uv run ruff check src tests

format-check:
	uv run ruff format --check src tests

typecheck:
	uv run mypy src tests

test:
	uv run pytest

check: lint format-check typecheck test

up:
	docker compose up --build -d

down:
	docker compose down

mlflow:
	docker compose up -d mlflow

train:
	docker compose --profile batch up --build --abort-on-container-exit --exit-code-from train train

train-all:
	FEATURE_STORE_TYPE=batch FEATURE_DOMAIN=credit $(MAKE) train
	FEATURE_STORE_TYPE=batch FEATURE_DOMAIN=fraud $(MAKE) train
	FEATURE_STORE_TYPE=batch FEATURE_DOMAIN=churn $(MAKE) train
	FEATURE_STORE_TYPE=real_time FEATURE_DOMAIN=fraud $(MAKE) train

notebook:
	docker compose --profile explore up --build -d jupyter

clean:
	rm -rf .coverage .pytest_cache .mypy_cache .ruff_cache htmlcov mlruns mlartifacts artifacts || true
	find . -type d -name __pycache__ -prune -exec rm -rf {} + || true
	find . -type d -name .ipynb_checkpoints -prune -exec rm -rf {} + || true
