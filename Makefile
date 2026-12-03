.PHONY: install repro experiments test format lint

install_uv:
	@echo "Installing uv..."
	@curl -LsSf https://astral.sh/uv/install.sh | sh
	@export PATH="$HOME/.local/bin:$PATH"
install:
	@uv sync 
	@echo
	@echo ------------------ PROJECT READY ---------------------- 
	@echo "Activate env: source .venv/bin/activate"
	@echo "Enable dvc: dvc remote modify --local jisap-tecnalia password <password>"
	@echo "Launch template: make repro"
	@echo


repro:
	@echo "Running ..."
	# python3 -m src.plot_coordinates 
	python3 -m src.fit_model


experiments:
	python3 -m src.experiments

test:
	python3 -m pytest

format:
	ruff format src

lint:
	ruff check src