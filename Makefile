.PHONY: help setup install clean test lint typecheck format run backtest tune docker-build docker-run docker-stop

# Variables
PYTHON := python
PIP := pip
PYTEST := pytest
RUFF := ruff
MYPY := mypy

# Default mode and symbol for run target
mode ?= paper
symbol ?= XAUUSD
timeframes ?= M5 M15

# Backtest date range
from ?= 2024-01-01
to ?= 2024-12-31

# Colors for output
CYAN := \033[0;36m
GREEN := \033[0;32m
YELLOW := \033[0;33m
RED := \033[0;31m
NC := \033[0m  # No Color

help: ## Show this help message
	@echo "$(CYAN)Malvorn - Available Commands$(NC)"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "$(GREEN)%-20s$(NC) %s\n", $$1, $$2}'

setup: ## Create directories and initial setup
	@echo "$(CYAN)Setting up project structure...$(NC)"
	@mkdir -p data/state data/cache logs models backtest_reports
	@if [ ! -f .env ]; then cp .env.example .env && echo "$(YELLOW)Created .env from .env.example - please edit with your credentials$(NC)"; fi
	@echo "$(GREEN)Setup complete!$(NC)"

install: ## Install Python dependencies
	@echo "$(CYAN)Installing dependencies...$(NC)"
	@$(PIP) install --upgrade pip
	@$(PIP) install -r requirements.txt
	@echo "$(GREEN)Dependencies installed!$(NC)"

clean: ## Clean temporary files and caches
	@echo "$(CYAN)Cleaning temporary files...$(NC)"
	@find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete
	@find . -type f -name "*.pyo" -delete
	@find . -type f -name "*.pyd" -delete
	@find . -type f -name ".coverage" -delete
	@find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name "htmlcov" -exec rm -rf {} + 2>/dev/null || true
	@echo "$(GREEN)Cleanup complete!$(NC)"

test: ## Run all tests with pytest
	@echo "$(CYAN)Running tests...$(NC)"
	@$(PYTEST) tests/ -v --tb=short

test-cov: ## Run tests with coverage report
	@echo "$(CYAN)Running tests with coverage...$(NC)"
	@$(PYTEST) tests/ -v --cov=src --cov-report=html --cov-report=term-missing

test-fast: ## Run tests without coverage (fast)
	@echo "$(CYAN)Running fast tests...$(NC)"
	@$(PYTEST) tests/ -v -x --tb=short

lint: ## Run ruff linter
	@echo "$(CYAN)Running linter...$(NC)"
	@$(RUFF) check src/ tests/

lint-fix: ## Run ruff linter with auto-fix
	@echo "$(CYAN)Running linter with auto-fix...$(NC)"
	@$(RUFF) check src/ tests/ --fix

typecheck: ## Run mypy type checker
	@echo "$(CYAN)Running type checker...$(NC)"
	@$(MYPY) src/

format: ## Format code with ruff
	@echo "$(CYAN)Formatting code...$(NC)"
	@$(RUFF) format src/ tests/

check: lint typecheck test ## Run all checks (lint + typecheck + test)
	@echo "$(GREEN)All checks passed!$(NC)"

dev-check: ## Run development checks (ruff + mypy + pytest)
	@echo "$(CYAN)Running development checks...$(NC)"
	@./scripts/dev_check.sh

ml-eval: ## Run ML evaluation (usage: make ml-eval symbol=XAUUSD)
	@echo "$(CYAN)Running ML evaluation for $(symbol)...$(NC)"
	@$(PYTHON) -m src.ml.evaluate --config configs/config.balanced.yaml --symbol $(symbol) --from $(from) --to $(to) --method purged

wf: ## Run walk-forward analysis (usage: make wf symbol=XAUUSD)
	@echo "$(CYAN)Running walk-forward analysis for $(symbol)...$(NC)"
	@$(PYTHON) -m src.training.walk_forward --config configs/config.balanced.yaml --symbol $(symbol) --from $(from) --to $(to) --train-bars 10000 --test-bars 3000 --step-bars 2000

smoke: ## Run smoke test (usage: make smoke symbol=XAUUSD from=2024-06-01 to=2024-06-07)
	@echo "$(CYAN)Running smoke test for $(symbol)...$(NC)"
	@$(PYTHON) scripts/smoke_run.py --config configs/config.balanced.yaml --symbol $(symbol) --from $(from) --to $(to)

run: ## Run trader (usage: make run mode=paper symbol=XAUUSD)
	@echo "$(CYAN)Starting trader in $(mode) mode for $(symbol)...$(NC)"
	@$(PYTHON) -m src.runner --mode $(mode) --symbol $(symbol) --timeframes $(timeframes)

backtest: ## Run backtest (usage: make backtest symbol=XAUUSD from=2024-01-01 to=2024-12-31)
	@echo "$(CYAN)Running backtest for $(symbol) from $(from) to $(to)...$(NC)"
	@$(PYTHON) -m src.runner --mode backtest --symbol $(symbol) --timeframes $(timeframes) --from $(from) --to $(to)

tune: ## Run hyperparameter tuning (usage: make tune symbol=XAUUSD)
	@echo "$(CYAN)Running hyperparameter tuning for $(symbol)...$(NC)"
	@$(PYTHON) -m src.training.optuna_tuner --symbol $(symbol) --from $(from) --to $(to) --n-trials 100

walk-forward: ## Run walk-forward analysis (usage: make walk-forward symbol=XAUUSD)
	@echo "$(CYAN)Running walk-forward analysis for $(symbol)...$(NC)"
	@$(PYTHON) -m src.training.walk_forward --symbol $(symbol) --train-months 6 --test-months 2 --from $(from) --to $(to)

train-ml: ## Train ML model (usage: make train-ml symbol=XAUUSD)
	@echo "$(CYAN)Training ML model for $(symbol)...$(NC)"
	@$(PYTHON) -m src.ml.pipeline --train --symbol $(symbol) --from $(from) --to $(to)

reset-state: ## Reset learned weights and thresholds to config defaults
	@echo "$(YELLOW)Resetting state to config defaults...$(NC)"
	@rm -rf data/state/
	@mkdir -p data/state
	@echo "$(GREEN)State reset complete!$(NC)"

docker-build: ## Build Docker image
	@echo "$(CYAN)Building Docker image...$(NC)"
	@docker-compose build

docker-run: ## Run trader in Docker (usage: make docker-run mode=paper)
	@echo "$(CYAN)Starting trader in Docker ($(mode) mode)...$(NC)"
	@docker-compose up

docker-run-bg: ## Run trader in Docker background
	@echo "$(CYAN)Starting trader in Docker (background)...$(NC)"
	@docker-compose up -d

docker-backtest: ## Run backtest in Docker
	@echo "$(CYAN)Running backtest in Docker...$(NC)"
	@docker-compose --profile backtest run --rm backtester

docker-stop: ## Stop Docker containers
	@echo "$(CYAN)Stopping Docker containers...$(NC)"
	@docker-compose down

docker-logs: ## View Docker logs
	@docker-compose logs -f

docker-shell: ## Open shell in Docker container
	@docker-compose run --rm trader /bin/bash

ci: lint typecheck test ## Run CI checks locally
	@echo "$(GREEN)CI checks complete!$(NC)"

install-dev: install ## Install development dependencies
	@echo "$(CYAN)Installing development dependencies...$(NC)"
	@$(PIP) install -r requirements.txt
	@echo "$(GREEN)Development setup complete!$(NC)"

logs: ## Tail application logs
	@tail -f logs/app.log

trades: ## View recent trades
	@if [ -f data/trades.csv ]; then \
		tail -20 data/trades.csv | column -t -s,; \
	else \
		echo "$(YELLOW)No trades file found$(NC)"; \
	fi

stats: ## Show trading statistics (requires jq)
	@if [ -f data/trades.csv ]; then \
		echo "$(CYAN)Trade Statistics:$(NC)"; \
		echo "Total Trades: $$(tail -n +2 data/trades.csv | wc -l)"; \
		echo "Profitable: $$(tail -n +2 data/trades.csv | awk -F, '$$9 > 0' | wc -l)"; \
		echo "Losses: $$(tail -n +2 data/trades.csv | awk -F, '$$9 < 0' | wc -l)"; \
	else \
		echo "$(YELLOW)No trades file found$(NC)"; \
	fi

init: setup install ## Initialize project (setup + install)
	@echo "$(GREEN)Project initialized! Edit .env and config.yaml, then run 'make run'$(NC)"

# ============================================================================
# Config Presets
# ============================================================================

preset-conservative: ## Run conservative preset (paper mode)
	@echo "$(CYAN)Running conservative preset...$(NC)"
	$(PYTHON) -m src.runner --mode paper --config configs/config.conservative.yaml --symbol XAUUSD --timeframes M5 M15

preset-balanced: ## Run balanced preset (paper mode)
	@echo "$(CYAN)Running balanced preset...$(NC)"
	$(PYTHON) -m src.runner --mode paper --config configs/config.balanced.yaml --symbol XAUUSD --timeframes M5 M15

backtest-conservative: ## Backtest conservative preset
	@echo "$(CYAN)Backtesting conservative preset...$(NC)"
	$(PYTHON) -m src.runner --mode backtest --config configs/config.conservative.yaml --symbol XAUUSD --from 2024-01-01 --to 2024-12-31

backtest-balanced: ## Backtest balanced preset
	@echo "$(CYAN)Backtesting balanced preset...$(NC)"
	$(PYTHON) -m src.runner --mode backtest --config configs/config.balanced.yaml --symbol XAUUSD --from 2024-01-01 --to 2024-12-31

train-ml-balanced: ## Train ML model with balanced preset
	@echo "$(CYAN)Training ML model (balanced preset)...$(NC)"
	$(PYTHON) -m src.ml.pipeline --config configs/config.balanced.yaml --symbol XAUUSD --from 2023-01-01 --to 2024-12-31

walk-forward-balanced: ## Walk-forward validation with balanced preset
	@echo "$(CYAN)Running walk-forward analysis (balanced preset)...$(NC)"
	$(PYTHON) -m src.training.walk_forward --config configs/config.balanced.yaml --symbol XAUUSD --from 2023-01-01 --to 2025-01-01

ci-all: ## Run all CI checks (lint + typecheck + test)
	@echo "$(CYAN)Running full CI suite...$(NC)"
	$(RUFF) check .
	$(MYPY) src
	$(PYTEST) -q

