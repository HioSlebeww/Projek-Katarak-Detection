.PHONY: install lint test audit baseline improved

install:
	pip install -e ".[dev]"

lint:
	ruff check .

test:
	pytest

audit:
	katarak audit -c configs/baseline_glcm_rf.yaml

baseline:
	katarak train -c configs/baseline_glcm_rf.yaml

improved:
	katarak train -c configs/glcm_rf_improved.yaml
