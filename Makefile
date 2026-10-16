.PHONY: install test lint check-data run train clean

DATA ?= data/raw/AFCD Release 3 - Nutrient profiles.xlsx

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests

check-data:
	afcd-audit check-data --data "$(DATA)"

run:
	afcd-audit run --data "$(DATA)" --out reports

train:
	afcd-audit train --data "$(DATA)" --out models/model.joblib

clean:
	rm -rf .pytest_cache .ruff_cache build *.egg-info
