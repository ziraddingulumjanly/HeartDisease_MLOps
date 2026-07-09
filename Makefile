.PHONY: install test lint train train-fast api docker-build docker-run

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check src tests

train:
	python -m brfss_heart_disease.train

train-fast:
	python -m brfss_heart_disease.train --fast

api:
	uvicorn brfss_heart_disease.api:app --host 0.0.0.0 --port 8000

docker-build:
	docker build -t brfss-heart-api .

docker-run:
	docker run --rm -p 8000:8000 -v "$$(pwd)/models:/app/models" brfss-heart-api
