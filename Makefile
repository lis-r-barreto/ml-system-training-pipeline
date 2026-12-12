.PHONY: install lint format-check typecheck test check up down train mlflow clean

install:
	uv sync --extra feature --extra train --extra dev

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

clean:
	rm -rf .coverage .pytest_cache .mypy_cache .ruff_cache htmlcov mlruns mlartifacts artifacts || true
	find . -type d -name __pycache__ -prune -exec rm -rf {} + || true
	find . -type d -name .ipynb_checkpoints -prune -exec rm -rf {} + || true
