.PHONY: install dev ui test lint evaluate study benchmark up down

install:
	python -m pip install -r requirements-dev.txt

dev:
	python scripts/dev.py

ui:
	cd frontend && npm ci && npm run build

test:
	python -m pytest -q

lint:
	python -m ruff check .

evaluate:
	python scripts/run_experiment.py

study:
	python -m evaluation.collect pairs
	python -m evaluation.collect answers
	SMALL_MODEL=qwen3:0.6b python -m evaluation.collect answers
	python -m evaluation.collect judge
	python -m evaluation.analyze

benchmark:
	python -m evaluation.benchmark

up:
	docker compose up --build -d

down:
	docker compose down
