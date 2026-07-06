.PHONY: install data eda train explain test lint api docker-build docker-run clean

install:
	pip install -r requirements.txt

data:
	python scripts/generate_churn_data.py --rows 8000 --seed 42

eda:
	python scripts/run_eda.py

train:
	python -m src.churn.train

explain:
	python -m src.churn.explain

test:
	pytest --cov=src --cov-report=term-missing

lint:
	ruff check src/ tests/ scripts/

api:
	uvicorn src.churn.api:app --reload --port 8000

docker-build:
	docker build -t churn-prediction-api:latest .

docker-run:
	docker compose up --build

clean:
	rm -rf models/*.joblib models/*.json models/*.png
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache coverage.xml
