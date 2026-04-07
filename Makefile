# Makefile for Maternal Health Prediction System

.PHONY: install train test web clean lint format

# Installation
install:
	pip install -e .
	pip install -r requirements-dev.txt

# Training
train:
	python main.py --train

# Data generation
data-large:
	@echo "Generating large datasets (10K+ samples)..."
	python3 generate_large_datasets.py

# Testing
test:
	python main.py --test
	pytest tests/ -v

# Web application
web:
	python main.py --web

# Code quality
lint:
	flake8 src/ tests/
	pylint src/maternal_health/

format:
	black src/ tests/
	isort src/ tests/

# Cleanup
clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	rm -rf build/ dist/ *.egg-info/

# Documentation
docs:
	cd docs && make html

# Docker
docker-build:
	docker build -t maternal-health-predictor .

docker-run:
	docker run -p 8501:8501 maternal-health-predictor

# Development setup
dev-setup: install
	pre-commit install

# All-in-one setup
setup: dev-setup train

# Help
help:
	@echo "Available commands:"
	@echo "  install     - Install package and dependencies"
	@echo "  train       - Train all models"
	@echo "  test        - Run tests"
	@echo "  web         - Launch web application"
	@echo "  lint        - Run code linting"
	@echo "  format      - Format code"
	@echo "  clean       - Clean temporary files"
	@echo "  setup       - Complete development setup"
	@echo "  data-large  - Generate large datasets (10K+ samples)"