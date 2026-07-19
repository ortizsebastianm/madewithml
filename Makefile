# Makefile
SHELL = /bin/bash

# Styling
.PHONY: style
style:
	find madewithml tests scripts notebooks deploy -name "*.py" -print0 | xargs -0 pyupgrade --py39-plus
	python3 -m isort madewithml tests scripts notebooks deploy
	find madewithml tests scripts notebooks deploy -name "*.py" -print0 | xargs -0 -n 1 black
	flake8 madewithml tests scripts notebooks deploy

.PHONY: style-check
style-check:
	find madewithml tests scripts notebooks deploy -name "*.py" -print0 | xargs -0 -n 1 black --check
	python3 -m isort --check-only madewithml tests scripts notebooks deploy
	flake8 madewithml tests scripts notebooks deploy

# Cleaning
.PHONY: clean
clean: style
	python notebooks/clear_cell_nums.py
	find . -type f -name "*.DS_Store" -ls -delete
	find . | grep -E "(__pycache__|\.pyc|\.pyo)" | xargs rm -rf
	find . | grep -E ".pytest_cache" | xargs rm -rf
	find . | grep -E ".ipynb_checkpoints" | xargs rm -rf
	rm -rf .coverage*

# Notebook evidence
.PHONY: notebook-evidence
notebook-evidence:
	python scripts/run_notebook_with_evidence.py notebooks/madewithml.ipynb

# Testing
.PHONY: test-non-training
test-non-training:
	python -m pytest -q tests/code tests/data tests/model
