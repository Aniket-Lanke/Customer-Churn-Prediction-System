.PHONY: install generate clean-data features train evaluate dashboard-export serve pipeline test lint format

PYTHON ?= python

install:
	$(PYTHON) -m pip install -e ".[dev]"

generate:
	$(PYTHON) -m churn_system.cli generate-data

pipeline:
	$(PYTHON) -m churn_system.cli run-all

serve:
	$(PYTHON) -m churn_system.cli serve

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m flake8 src tests

format:
	$(PYTHON) -m black src tests
