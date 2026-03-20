"""
FraudShield API — FastAPI Application
Real-time fraud detection REST API with Redis caching, Prometheus metrics,
and full OpenAPI documentation.
"""
import uuid
import time
import logging
import yaml
from pathlib import Path
from datetime import datetime
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Request, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, PlainTextResponse
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

from .schemas import (
    TransactionRequest, PredictionResponse, BatchTransactionRequest,
    BatchPredictionResponse, ModelInfoResponse, AlertEvent, HealthResponse,
    MetricsResponse,
)

# Adjust import path for standalone or package usage
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.features.feature_engine import RealTimeFeatureEngine, get_redis_client
from src.models.predictor import FraudPredictor
from src.monitoring.drift_monitor import DriftMonitor

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def load_config() -> dict:
    config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


# ── App State ─────────────────────────────────────────────────────────────────
class AppState:
    config: dict = {}
    redis = None
    feature_engine: Optional[RealTimeFeatureEngine] = None
    predictor: Optional[FraudPredictor] = None
    drift_monitor: Optional[DriftMonitor] = None
    alerts: List[AlertEvent] = []
    start_time: float = time.time()
    prediction_latencies: List[float] = []
    total_predictions: int = 0
    fraud_count: int = 0


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / Shutdown lifecycle."""
    logger.info("🚀 FraudShield API starting up...")
    state.config = load_config()
    state.redis = get_redis_client(state.config)
    state.feature_engine = RealTimeFeatureEngine(redis_client=state.redis, config=state.config)
    state.predictor = FraudPredictor(redis_client=state.redis, threshold=state.config["model"]["threshold"])
    state.drift_monitor = DriftMonitor(config=state.config)
    logger.info("✅ All components initialized")
    yield
    logger.info("🛑 FraudShield API shutting down")


app = FastAPI(
    title="FraudShield MLOps API",
    description=(
        "## Real-Time Fraud Detection System\n\n"
        "An end-to-end MLOps pipeline for financial fraud detection with:\n"
        "- **Real-time feature engineering** with Redis sliding windows\n"
        "- **Sub-100ms inference** via XGBoost/RandomForest\n"
        "- **Prometheus metrics** for observability\n"
        "- **Evidently AI drift monitoring**\n"
        "- **MLflow experiment tracking**\n\n"
        "Built by **SynthLink Technologies** — Nairobi, Kenya 🇰🇪"
    ),
    version="1.0.0",
    contact={"name": "Tito Kilonzo", "url": "https://github.com/TitoKilonzo"},
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _score_transaction(req: TransactionRequest) -> PredictionResponse:
    """Core scoring logic shared by single + batch endpoints."""
    # Assign transaction ID if missing
    txn_id = req.transaction_id or f"TXN_{uuid.uuid4().hex[:12].upper()}"

    txn_dict = req.model_dump()
    txn_dict["transaction_id"] = txn_id

    # Compute features
    features = state.feature_engine.compute_features(txn_dict)
    features["transaction_id"] = txn_id

    # Get prediction
    result = state.predictor.predict(features)

    # Record transaction for future feature computation
    state.feature_engine.record_transaction(txn_dict)

    # Track metrics
    state.total_predictions += 1
    state.prediction_latencies.append(result["latency_ms"])
    if len(state.prediction_latencies) > 10000:
        state.prediction_latencies = state.prediction_latencies[-10000:]

    is_fraud = result.get("is_fraud", False)
    if is_fraud:
        state.fraud_count += 1

    alert_message = None
    if is_fraud and result.get("fraud_probability", 0) >= 0.8:
        alert_message = (
            f"🚨 HIGH-RISK TRANSACTION: {req.amount} {req.country} via {req.merchant_category}. "
            f"Fraud probability: {result['fraud_probability']:.1%}"
        )

    return PredictionResponse(
        transaction_id=txn_id,
        fraud_probability=result["fraud_probability"],
        is_fraud=is_fraud,
        risk_tier=result["risk_tier"],
        risk_emoji=result.get("risk_emoji", ""),
        threshold=result["threshold"],
        latency_ms=result["latency_ms"],
        model_version=result.get("model_version", "unknown"),
        scored_at=result.get("scored_at", datetime.now().isoformat()),
        cached=result.get("cached", False),
        alert_message=alert_message,
    )


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def root():
    """Welcome page."""
    return """
    <html><body style="font-family: monospace; background:#0d0d0d; color:#00ff88; padding:40px">
    <h1>🛡️ FraudShield MLOps API</h1>
    <p>Real-Time Fraud Detection — v1.0.0</p>
    <ul>
      <li><a href="/docs" style="color:#00aaff">📖 API Docs (Swagger)</a></li>
      <li><a href="/redoc" style="color:#00aaff">📚 ReDoc</a></li>
      <li><a href="/health" style="color:#00aaff">❤️ Health Check</a></li>
      <li><a href="/metrics" style="color:#00aaff">📊 Prometheus Metrics</a></li>
    </ul>
    </body></html>
    """


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Service health check."""
    redis_ok = False
    try:
        state.redis.set("_ping", "pong", ex=5)
        redis_ok = state.redis.get("_ping") == "pong"
    except Exception:
        pass

    return HealthResponse(
        status="healthy" if state.predictor and state.predictor.model else "degraded",
        timestamp=datetime.now().isoformat(),
        model_loaded=bool(state.predictor and state.predictor.model),
        redis_connected=redis_ok,
        version="1.0.0",
    )


@app.get("/metrics", response_class=PlainTextResponse, tags=["System"])
async def prometheus_metrics():
    """Prometheus metrics endpoint."""
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
async def model_info():
    """Return model metadata and performance metrics."""
    if not state.predictor:
        raise HTTPException(503, "Model not initialized")
    info = state.predictor.get_model_info()
    return ModelInfoResponse(
        loaded=info["loaded"],
        algorithm=info.get("algorithm", "unknown"),
        trained_at=info.get("trained_at", "unknown"),
        threshold=info["threshold"],
        feature_count=info["feature_count"],
        metrics=info.get("metrics", {}),
    )


@app.post("/model/reload", tags=["Model"])
async def reload_model():
    """Hot-reload the model from disk (no downtime)."""
    if not state.predictor:
        raise HTTPException(503, "Predictor not initialized")
    state.predictor.reload_model()
    return {"status": "reloaded", "timestamp": datetime.now().isoformat()}


@app.post("/predict", response_model=PredictionResponse, tags=["Scoring"])
async def predict_transaction(request: TransactionRequest, background_tasks: BackgroundTasks):
    """
    Score a single transaction for fraud risk.

    Returns fraud probability, risk tier, and inference latency.
    Target latency: **< 100ms**.
    """
    if not state.predictor or not state.predictor.model:
        raise HTTPException(503, detail="Model not loaded. Run train_model.py first.")
    try:
        response = _score_transaction(request)

        # Fire alert in background if high risk
        if response.is_fraud and response.fraud_probability >= 0.8:
            alert = AlertEvent(
                alert_id=f"ALT_{uuid.uuid4().hex[:8].upper()}",
                transaction_id=response.transaction_id,
                user_id=request.user_id,
                fraud_probability=response.fraud_probability,
                risk_tier=response.risk_tier,
                amount=request.amount,
                merchant_category=request.merchant_category,
                country=request.country,
                triggered_at=datetime.now().isoformat(),
            )
            background_tasks.add_task(_store_alert, alert)

        return response
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(500, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Scoring"])
async def predict_batch(request: BatchTransactionRequest):
    """
    Score multiple transactions in a single request (max 500).
    Higher throughput than individual calls.
    """
    if not state.predictor or not state.predictor.model:
        raise HTTPException(503, detail="Model not loaded. Run train_model.py first.")
    try:
        results = [_score_transaction(txn) for txn in request.transactions]
        fraud_results = [r for r in results if r.is_fraud]
        avg_latency = sum(r.latency_ms for r in results) / len(results)
        return BatchPredictionResponse(
            total=len(results),
            fraud_count=len(fraud_results),
            fraud_rate=len(fraud_results) / len(results),
            avg_latency_ms=round(avg_latency, 3),
            results=results,
        )
    except Exception as e:
        logger.error(f"Batch prediction error: {e}", exc_info=True)
        raise HTTPException(500, detail=str(e))


@app.get("/alerts", response_model=List[AlertEvent], tags=["Monitoring"])
async def get_alerts(limit: int = 50, unacknowledged_only: bool = False):
    """Retrieve fraud alerts (most recent first)."""
    alerts = state.alerts[-limit:][::-1]
    if unacknowledged_only:
        alerts = [a for a in alerts if not a.is_acknowledged]
    return alerts


@app.patch("/alerts/{alert_id}/acknowledge", tags=["Monitoring"])
async def acknowledge_alert(alert_id: str):
    """Mark a fraud alert as acknowledged."""
    for alert in state.alerts:
        if alert.alert_id == alert_id:
            alert.is_acknowledged = True
            return {"status": "acknowledged", "alert_id": alert_id}
    raise HTTPException(404, detail=f"Alert {alert_id} not found")


@app.get("/monitoring/metrics", response_model=MetricsResponse, tags=["Monitoring"])
async def system_metrics():
    """Live system performance metrics."""
    latencies = state.prediction_latencies or [0]
    import numpy as np
    return MetricsResponse(
        total_predictions=state.total_predictions,
        fraud_detected=state.fraud_count,
        fraud_rate=state.fraud_count / max(state.total_predictions, 1),
        avg_latency_ms=round(float(np.mean(latencies)), 3),
        p95_latency_ms=round(float(np.percentile(latencies, 95)), 3),
        p99_latency_ms=round(float(np.percentile(latencies, 99)), 3),
        uptime_seconds=round(time.time() - state.start_time, 1),
        model_version=state.predictor.metadata.get("trained_at", "unknown") if state.predictor else "unknown",
    )


@app.post("/monitoring/drift", tags=["Monitoring"])
async def run_drift_check(n_samples: int = 500):
    """
    Run Evidently AI drift detection against reference dataset.
    Compares recent predictions vs training distribution.
    """
    if not state.drift_monitor:
        raise HTTPException(503, "Drift monitor not initialized")
    try:
        report = state.drift_monitor.run_drift_check(n_samples=n_samples)
        return report
    except Exception as e:
        logger.error(f"Drift check failed: {e}", exc_info=True)
        raise HTTPException(500, detail=str(e))


# ── Background Tasks ──────────────────────────────────────────────────────────

async def _store_alert(alert: AlertEvent):
    state.alerts.append(alert)
    if len(state.alerts) > 1000:
        state.alerts = state.alerts[-1000:]
    logger.warning(f"🚨 FRAUD ALERT: {alert.alert_id} | user={alert.user_id} | prob={alert.fraud_probability:.2%} | {alert.amount} {alert.country}")
