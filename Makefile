.PHONY: install train demo api test lint docker-up docker-down clean help

# ── Setup ─────────────────────────────────────────────────────────────────────
install:
	pip install -r requirements.txt
	mkdir -p data models reports mlruns
	@echo "✅ Dependencies installed"

# ── Pipeline ──────────────────────────────────────────────────────────────────
train:
	python scripts/train_model.py

train-rf:
	python scripts/train_model.py --algorithm random_forest

demo:
	python scripts/run_demo.py --tps 15 --duration 60

demo-fast:
	python scripts/run_demo.py --tps 50 --duration 30 --fraud-ratio 0.05

# ── API Server ────────────────────────────────────────────────────────────────
api:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

api-prod:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 4

mlflow-ui:
	mlflow ui --port 5000

# ── Testing ───────────────────────────────────────────────────────────────────
test:
	pytest tests/ -v --tb=short

test-cov:
	pytest tests/ -v --cov=src --cov-report=html --cov-report=term

test-unit:
	pytest tests/test_all.py -v -k "not TestAPI" --tb=short

test-api:
	pytest tests/test_all.py::TestAPI -v --tb=short

# ── Lint ──────────────────────────────────────────────────────────────────────
lint:
	ruff check src/ scripts/ tests/

# ── Docker ────────────────────────────────────────────────────────────────────
docker-up:
	docker compose up -d redis mlflow api prometheus grafana
	@echo "Services running:"
	@echo "  API:        http://localhost:8000/docs"
	@echo "  MLflow:     http://localhost:5000"
	@echo "  Grafana:    http://localhost:3000  (admin/fraudshield)"
	@echo "  Prometheus: http://localhost:9090"

docker-train:
	docker compose --profile training up trainer

docker-kafka:
	docker compose --profile kafka up -d zookeeper kafka

docker-down:
	docker compose down -v

docker-logs:
	docker compose logs -f api

# ── Cleanup ───────────────────────────────────────────────────────────────────
clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache htmlcov .coverage coverage.xml

clean-all: clean
	rm -rf data/ models/ reports/ mlruns/
	@echo "⚠️  All generated data and models removed"

# ── Help ──────────────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "FraudShield MLOps — Available Commands"
	@echo "======================================="
	@echo ""
	@echo "  make install      Install Python dependencies"
	@echo "  make train        Train XGBoost model (recommended)"
	@echo "  make train-rf     Train Random Forest model"
	@echo "  make demo         Run 60s live stream demo (15 TPS)"
	@echo "  make demo-fast    Run 30s fast demo (50 TPS)"
	@echo "  make api          Start API with auto-reload (dev)"
	@echo "  make api-prod     Start API with 4 workers (prod)"
	@echo "  make mlflow-ui    Open MLflow experiment browser"
	@echo "  make test         Run all tests"
	@echo "  make test-cov     Run tests with HTML coverage report"
	@echo "  make lint         Lint source code with ruff"
	@echo "  make docker-up    Start all services with Docker Compose"
	@echo "  make docker-down  Stop all Docker services"
	@echo "  make clean        Remove temporary files"
	@echo ""
