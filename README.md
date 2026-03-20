# 🛡️ FraudShield — Real-Time Fraud Detection MLOps Pipeline

> A production-grade, end-to-end MLOps system for financial fraud detection.  
> Processes transactions in **real-time**, tracks model experiments, monitors drift, and triggers alerts.

Built by **[Tito Kilonzo](https://github.com/TitoKilonzo)** | SynthLink Technologies 🇰🇪

---

## 📐 Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                          FraudShield MLOps Pipeline                          │
│                                                                              │
│  ┌─────────────┐    ┌──────────────────┐    ┌──────────────────────────────┐ │
│  │ Transaction │───▶│ Feature Engine   │───▶│     XGBoost Classifier       │ │
│  │  Stream     │    │ (Redis Windows)  │    │  (< 100ms inference)         │ │
│  └─────────────┘    └──────────────────┘    └──────────────┬───────────────┘ │
│         ▲                                                   │                │
│  ┌──────┴──────┐                                  ┌────────▼────────┐       │
│  │   Kafka /   │                                  │   FastAPI REST  │       │
│  │  Simulator  │                                  │   + Prometheus  │       │
│  └─────────────┘                                  └────────┬────────┘       │
│                                                            │                │
│  ┌─────────────┐    ┌──────────────────┐    ┌────────────▼────────────────┐ │
│  │   MLflow    │    │  Evidently AI    │    │  Fraud Alerts + Dashboard   │ │
│  │ Experiment  │    │  Drift Monitor   │    │  (Grafana + Prometheus)     │ │
│  │  Tracking   │    └──────────────────┘    └─────────────────────────────┘ │
│  └─────────────┘                                                             │
└──────────────────────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start (5 minutes)

### Prerequisites
- Python 3.11+
- pip

### 1. Install dependencies
```bash
pip install -r requirements.txt
mkdir -p data models reports mlruns
```

### 2. Train the model
```bash
python scripts/train_model.py
# Optional flags:
#   --algorithm random_forest
#   --samples 100000
#   --fraud-ratio 0.02
```

### 3. Run live stream demo
```bash
python scripts/run_demo.py
# Optional flags:
#   --tps 20          (transactions per second)
#   --duration 90     (seconds to run)
#   --fraud-ratio 0.05
```

### 4. Start the API server
```bash
uvicorn src.api.main:app --reload
# API Docs: http://localhost:8000/docs
```

### 5. View MLflow experiments
```bash
mlflow ui --port 5000
# Dashboard: http://localhost:5000
```

---

## 🐳 Docker (Full Stack)

```bash
# Start all services (API, Redis, MLflow, Prometheus, Grafana)
docker compose up -d

# URLs:
#   API + Swagger:  http://localhost:8000/docs
#   MLflow:         http://localhost:5000
#   Grafana:        http://localhost:3000   (admin / fraudshield)
#   Prometheus:     http://localhost:9090

# Train model inside Docker
docker compose --profile training up trainer

# Enable Kafka streaming
docker compose --profile kafka up -d zookeeper kafka
```

---

## 📁 Project Structure

```
fraud-detection-mlops/
├── config/
│   ├── config.yaml             # Central configuration
│   └── prometheus.yml          # Prometheus scrape config
├── src/
│   ├── data/
│   │   └── data_generator.py   # Synthetic fraud transaction generator
│   ├── features/
│   │   └── feature_engine.py   # Real-time sliding-window feature engineering
│   ├── models/
│   │   ├── trainer.py          # MLflow-tracked model training
│   │   └── predictor.py        # Real-time inference engine (<100ms)
│   ├── api/
│   │   ├── main.py             # FastAPI application
│   │   └── schemas.py          # Pydantic request/response models
│   ├── streaming/
│   │   └── producer_consumer.py # Kafka / async queue stream processing
│   └── monitoring/
│       └── drift_monitor.py    # Evidently AI data drift detection
├── scripts/
│   ├── train_model.py          # End-to-end training pipeline CLI
│   └── run_demo.py             # Live stream demo with terminal dashboard
├── tests/
│   └── test_all.py             # Full test suite (unit + integration + perf)
├── .github/
│   └── workflows/
│       └── ci-cd.yml           # GitHub Actions: lint → test → train → deploy
├── docker-compose.yml
├── Dockerfile
├── Makefile                    # Convenience commands
├── requirements.txt
└── README.md
```

---

## 🔬 Feature Engineering

The `RealTimeFeatureEngine` computes **23 features** per transaction using Redis sliding windows:

| Category | Features |
|----------|----------|
| **Velocity** | `txn_count_1h`, `txn_count_6h`, `txn_count_24h`, `amount_sum_1h`, `amount_sum_24h` |
| **Statistical** | `avg_amount_24h`, `std_amount_24h`, `amount_zscore`, `amount_ratio_to_avg` |
| **Temporal** | `hour_of_day`, `day_of_week`, `is_weekend`, `is_night_hour`, `time_since_last_txn` |
| **Behavioral** | `is_new_device`, `is_new_country`, `category_freq_24h`, `distinct_cats_24h` |
| **Risk Signals** | `is_international`, `is_online`, `is_high_amount`, `amount_log` |

---

## 📊 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Service health check |
| `GET` | `/model/info` | Model metadata & metrics |
| `POST` | `/model/reload` | Hot-reload model (zero downtime) |
| `POST` | `/predict` | Score a single transaction |
| `POST` | `/predict/batch` | Score up to 500 transactions |
| `GET` | `/alerts` | Retrieve fraud alert history |
| `PATCH` | `/alerts/{id}/acknowledge` | Mark alert as reviewed |
| `GET` | `/monitoring/metrics` | Live system metrics (TPS, latency) |
| `POST` | `/monitoring/drift` | Run Evidently AI drift check |
| `GET` | `/metrics` | Prometheus metrics scrape |

### Sample Request
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "USR_KILONZO01",
    "amount": 15000.00,
    "merchant_category": "wire_transfer",
    "country": "CN",
    "is_international": true,
    "is_online": true,
    "device_fingerprint": "DEV_NEWDEVICE999"
  }'
```

### Sample Response
```json
{
  "transaction_id": "TXN_A1B2C3D4E5F6",
  "fraud_probability": 0.8934,
  "is_fraud": true,
  "risk_tier": "CRITICAL",
  "risk_emoji": "🔴",
  "threshold": 0.423,
  "latency_ms": 4.7,
  "model_version": "2026-03-19T10:30:00",
  "scored_at": "2026-03-19T14:22:33.001Z",
  "cached": false,
  "alert_message": "🚨 HIGH-RISK TRANSACTION: 15000.0 CN via wire_transfer. Fraud probability: 89.3%"
}
```

---

## 📈 Performance Targets

| Metric | Target | Typical Result |
|--------|--------|----------------|
| Inference Latency (avg) | < 100ms | ~4–8ms |
| Inference Latency (p95) | < 100ms | ~12ms |
| System Throughput | > 100 TPS | 500–1000+ TPS |
| ROC-AUC | > 0.95 | ~0.97–0.99 |
| False Positive Rate | < 5% | ~2–4% |

---

## 🧪 Testing

```bash
# Run all tests
make test

# Run with coverage report
make test-cov

# Run specific test classes
pytest tests/test_all.py::TestRealTimeFeatureEngine -v
pytest tests/test_all.py::TestFraudPredictor -v
pytest tests/test_all.py::TestAPI -v
pytest tests/test_all.py::TestPerformance -v
```

---

## 🔄 Fraud Patterns Detected

The model is trained to detect 5 fraud archetypes:

| Pattern | Description | Signature |
|---------|-------------|-----------|
| **Card Testing** | Small amounts to verify stolen card | $0.01–$5 bursts, online |
| **Account Takeover** | High-value transfer after login | New device + large wire |
| **Unusual Location** | Transaction from foreign country | `is_international` + new country |
| **Late Night ATM** | Rapid ATM withdrawals at night | `is_night_hour` + burst velocity |
| **Rapid Drain** | Multiple electronics purchases | High velocity + high amounts |

---

## 🎛️ Configuration

All settings live in `config/config.yaml`:

```yaml
model:
  algorithm: xgboost       # or random_forest
  threshold: 0.5           # overridden by optimal threshold post-training
  
redis:
  use_fake: true           # Set false for production Redis

kafka:
  use_simulation: true     # Set false for real Kafka

monitoring:
  drift_threshold: 0.1     # Share of features drifted before alert
```

---

## 🛠️ Makefile Commands

```bash
make install      # Install dependencies
make train        # Train XGBoost model
make demo         # Run 60s live demo
make api          # Start dev API server
make test         # Run test suite
make docker-up    # Full stack with Docker
make help         # Show all commands
```

---

## 🧠 MLOps Components

| Component | Tool | Purpose |
|-----------|------|---------|
| Experiment Tracking | **MLflow** | Log params, metrics, model artifacts |
| Drift Detection | **Evidently AI** | Detect feature distribution shift |
| Feature Store | **Redis** | Sub-millisecond sliding-window lookups |
| Stream Processing | **Kafka** / async queue | High-throughput transaction ingestion |
| Model Serving | **FastAPI** | REST API with async endpoints |
| Observability | **Prometheus + Grafana** | Latency, TPS, fraud rate dashboards |
| CI/CD | **GitHub Actions** | Lint → Test → Train → Docker → Deploy |

---

## 📄 License

MIT License — Free to use, modify, and distribute.

---

*Built with ❤️ in Nairobi, Kenya 🇰🇪 | SynthLink Technologies*
