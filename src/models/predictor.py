"""
Model Predictor — Real-Time Inference Engine
Loads the trained model, caches predictions in Redis, tracks latency metrics
"""
import time
import json
import logging
import numpy as np
import joblib
from pathlib import Path
from typing import Dict, Optional, List
from datetime import datetime

from prometheus_client import Counter, Histogram, Gauge

logger = logging.getLogger(__name__)

# ── Prometheus Metrics ────────────────────────────────────────────────────────
PREDICTION_COUNTER = Counter(
    "fraud_predictions_total", "Total predictions made", ["result"]
)
LATENCY_HISTOGRAM = Histogram(
    "prediction_latency_ms", "Prediction latency in milliseconds",
    buckets=[1, 5, 10, 25, 50, 100, 200, 500, 1000]
)
FRAUD_SCORE_GAUGE = Gauge("last_fraud_score", "Fraud probability of last prediction")
MODEL_LOAD_COUNTER = Counter("model_loads_total", "How many times model was reloaded")

FEATURE_COLUMNS = [
    "txn_count_1h", "txn_count_6h", "txn_count_24h",
    "amount", "amount_log", "avg_amount_24h", "std_amount_24h",
    "amount_sum_24h", "amount_sum_1h", "amount_zscore",
    "amount_ratio_to_avg", "time_since_last_txn",
    "hour_of_day", "day_of_week", "is_weekend", "is_night_hour",
    "is_new_device", "is_new_country", "category_freq_24h",
    "distinct_cats_24h", "is_international", "is_online", "is_high_amount",
]


class FraudPredictor:
    """
    Serves the fraud detection model for real-time scoring.

    Features:
    - Loads model from disk (or MLflow registry)
    - Redis prediction cache (TTL-based)
    - Sub-100ms inference target with latency tracking
    - Confidence scoring and risk tiers
    - Prometheus metrics export
    """

    RISK_TIERS = [
        (0.80, "CRITICAL",  "🔴"),
        (0.50, "HIGH",      "🟠"),
        (0.30, "MEDIUM",    "🟡"),
        (0.10, "LOW",       "🟢"),
        (0.00, "MINIMAL",   "⚪"),
    ]

    def __init__(
        self,
        model_path: Optional[str] = None,
        redis_client=None,
        threshold: float = 0.5,
        cache_ttl: int = 300,
    ):
        self.model_path = model_path or str(Path("models/fraud_model_xgboost.pkl"))
        self.redis = redis_client
        self.threshold = threshold
        self.cache_ttl = cache_ttl
        self.model = None
        self.metadata: Dict = {}
        self._load_model()

    def _load_model(self) -> None:
        """Load model from disk and metadata."""
        try:
            self.model = joblib.load(self.model_path)
            MODEL_LOAD_COUNTER.inc()

            meta_path = Path("models/model_metadata.json")
            if meta_path.exists():
                with open(meta_path) as f:
                    self.metadata = json.load(f)
                # Use optimal threshold from training if available
                opt = self.metadata.get("metrics", {}).get("optimal_threshold")
                if opt:
                    self.threshold = opt
            logger.info(f"✅ Model loaded from {self.model_path} | threshold={self.threshold:.3f}")
        except FileNotFoundError:
            logger.warning(f"Model not found at {self.model_path}. Run train_model.py first.")
            self.model = None

    def reload_model(self) -> None:
        """Hot-reload the model (called by background job on new versions)."""
        self._load_model()

    def predict(self, features: Dict[str, float]) -> Dict:
        """
        Score a single transaction.

        Args:
            features: dict from RealTimeFeatureEngine.compute_features()

        Returns:
            {
                transaction_id, fraud_probability, is_fraud, risk_tier,
                risk_emoji, threshold, latency_ms, model_version, cached
            }
        """
        if self.model is None:
            return {"error": "Model not loaded", "is_fraud": False, "fraud_probability": 0.0}

        txn_id = features.get("transaction_id", "")

        # Cache lookup
        if self.redis and txn_id:
            cached = self._get_cached(txn_id)
            if cached:
                cached["cached"] = True
                return cached

        # Build feature vector
        t0 = time.perf_counter()
        X = self._build_feature_vector(features)

        prob = float(self.model.predict_proba(X)[0, 1])
        is_fraud = prob >= self.threshold
        latency_ms = (time.perf_counter() - t0) * 1000

        # Prometheus
        LATENCY_HISTOGRAM.observe(latency_ms)
        FRAUD_SCORE_GAUGE.set(prob)
        PREDICTION_COUNTER.labels(result="fraud" if is_fraud else "legit").inc()

        result = {
            "transaction_id":   txn_id,
            "fraud_probability": round(prob, 6),
            "is_fraud":          bool(is_fraud),
            "risk_tier":         self._get_risk_tier(prob),
            "risk_emoji":        self._get_risk_emoji(prob),
            "threshold":         self.threshold,
            "latency_ms":        round(latency_ms, 3),
            "model_version":     self.metadata.get("trained_at", "unknown"),
            "scored_at":         datetime.now().isoformat(),
            "cached":            False,
        }

        # Cache result
        if self.redis and txn_id:
            self._set_cached(txn_id, result)

        return result

    def predict_batch(self, feature_list: List[Dict[str, float]]) -> List[Dict]:
        """Score a batch of transactions (higher throughput)."""
        if self.model is None:
            return [{"error": "Model not loaded"} for _ in feature_list]

        X = np.vstack([self._build_feature_vector(f) for f in feature_list])
        t0 = time.perf_counter()
        probs = self.model.predict_proba(X)[:, 1]
        total_ms = (time.perf_counter() - t0) * 1000
        per_ms = total_ms / len(feature_list)

        results = []
        for i, (feat, prob) in enumerate(zip(feature_list, probs)):
            prob = float(prob)
            is_fraud = prob >= self.threshold
            PREDICTION_COUNTER.labels(result="fraud" if is_fraud else "legit").inc()
            results.append({
                "transaction_id":   feat.get("transaction_id", f"batch_{i}"),
                "fraud_probability": round(prob, 6),
                "is_fraud":          bool(is_fraud),
                "risk_tier":         self._get_risk_tier(prob),
                "risk_emoji":        self._get_risk_emoji(prob),
                "threshold":         self.threshold,
                "latency_ms":        round(per_ms, 3),
                "cached":            False,
            })
        return results

    def _build_feature_vector(self, features: Dict[str, float]) -> np.ndarray:
        """Convert features dict to numpy array in column order."""
        vec = [float(features.get(col, 0.0)) for col in FEATURE_COLUMNS]
        arr = np.array(vec, dtype=np.float32).reshape(1, -1)
        return np.nan_to_num(arr, nan=0.0, posinf=999.0, neginf=-999.0)

    def _get_risk_tier(self, prob: float) -> str:
        for threshold, tier, _ in self.RISK_TIERS:
            if prob >= threshold:
                return tier
        return "MINIMAL"

    def _get_risk_emoji(self, prob: float) -> str:
        for threshold, _, emoji in self.RISK_TIERS:
            if prob >= threshold:
                return emoji
        return "⚪"

    def _cache_key(self, txn_id: str) -> str:
        return f"prediction:{txn_id}"

    def _get_cached(self, txn_id: str) -> Optional[Dict]:
        try:
            raw = self.redis.get(self._cache_key(txn_id))
            return json.loads(raw) if raw else None
        except Exception:
            return None

    def _set_cached(self, txn_id: str, result: Dict) -> None:
        try:
            self.redis.set(self._cache_key(txn_id), json.dumps(result), ex=self.cache_ttl)
        except Exception:
            pass

    def get_model_info(self) -> Dict:
        """Return model metadata for health checks."""
        return {
            "loaded": self.model is not None,
            "model_path": self.model_path,
            "threshold": self.threshold,
            "feature_count": len(FEATURE_COLUMNS),
            "algorithm": self.metadata.get("algorithm", "unknown"),
            "trained_at": self.metadata.get("trained_at", "unknown"),
            "metrics": self.metadata.get("metrics", {}),
        }
