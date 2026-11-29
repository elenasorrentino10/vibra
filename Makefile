PY ?= python

.PHONY: install test train demo simulate down dashboard check

install:          ## core + demo + test dependencies
	$(PY) -m pip install -e ".[dev,mlflow]"

test:
	$(PY) -m pytest

train:            ## train, export ONNX, write models/model_card.json
	$(PY) -m vibra.models.train --out models

demo:             ## whole system in one process, no Docker: demo_out/dashboard.png
	$(PY) -m vibra.demo

simulate:         ## full stack with Docker: MQTT, TimescaleDB, MLflow, Grafana
	docker compose up -d --build
	@echo "Grafana http://localhost:3000   MLflow http://localhost:5000"

check:            ## smoke test of the running stack
	$(PY) scripts/check_stack.py

down:
	docker compose down -v

dashboard:        ## regenerate the Grafana dashboard JSON
	$(PY) scripts/make_dashboard.py
