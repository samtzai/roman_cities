.PHONY: install repro test lint format check geodata

install:
	@uv sync
	@echo
	@echo ------------------ PROJECT READY ----------------------
	@echo "Activate env: source .venv/bin/activate"
	@echo "Run the pipeline: make repro"
	@echo

geodata:
	uv run dvc repro download_geodata

repro:
	uv run dvc repro

test:
	uv run pytest tests

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

format:
	uv run ruff check --fix src tests
	uv run ruff format src tests

check: lint test
