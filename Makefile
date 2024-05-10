BIN := $(CURDIR)/.venv/bin
PYTHON := 3.12.3
CUTOFF := 2024-04-27T00:00:00Z
FIRST := Streaming_Fraud_Detection_Point_in_Time_Features.ipynb
REST = $$(ls *.ipynb | grep -v $(FIRST))

.PHONY: help setup install requirements hooks lint format notebooks run-notebooks check

help:
	@grep -E '^[a-z-]+:' $(MAKEFILE_LIST) | cut -d: -f1

setup: install

install:
	uv venv --python $(PYTHON) .venv
	uv pip sync --python $(BIN)/python requirements-dev.txt

requirements:
	uv pip compile pyproject.toml --python-version 3.12 --exclude-newer $(CUTOFF) -o requirements.txt
	uv pip compile pyproject.toml --extra dev --python-version 3.12 --exclude-newer $(CUTOFF) -o requirements-dev.txt

hooks:
	$(BIN)/pre-commit install

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

notebooks:
	cd notebooks && $(BIN)/jupyter execute --inplace $(FIRST) && $(BIN)/jupyter execute --inplace $(REST)

run-notebooks:
	cd notebooks && $(BIN)/jupyter execute $(FIRST) && $(BIN)/jupyter execute $(REST)

check: lint run-notebooks
