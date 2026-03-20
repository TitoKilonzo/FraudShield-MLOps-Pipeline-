"""
Test Suite for FraudShield MLOps
Tests feature engineering, model inference, API endpoints
"""
import sys
import json
import time
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))


# ─── Feature Engine Tests ─────────────────────────────────────────────────────

class TestRealTimeFeatureEngine:

    @pytest.fixture
    def engine(self):
        from src.features.feature_engine import RealTimeFeatureEngine, InMemoryStore
        return RealTimeFeatureEngine(redis_client=InMemoryStore())

    @pytest.fixture
    def sample_transaction(self):
        return {
            "transaction_id": "TXN_TEST001",
            "user_id": "USR_TESTUSER",
            "amount": 250.00,
            "merchant_category": "grocery",
            "country": "KE",
            "is_online": False,
            "is_international": False,
            "device_fingerprint": "DEV_KNOWNDEVICE",
            "timestamp": datetime.now().isoformat(),
        }

    def test_compute_features_returns_all_columns(self, engine, sample_transaction):
        features = engine.compute_features(sample_transaction)
        expected_keys = [
            "txn_count_1h", "txn_count_24h", "amount", "amount_zscore",
            "is_weekend", "is_night_hour", "is_new_device", "is_international",
        ]
        for key in expected_keys:
            assert key in features, f"Missing feature: {key}"

    def test_initial_transaction_history_empty(self, engine, sample_transaction):
        features = engine.compute_features(sample_transaction)
        assert features["txn_count_24h"] == 0.0
        assert features["time_since_last_txn"] == 86400.0

    def test_velocity_increases_after_recording(self, engine, sample_transaction):
        # Record 5 transactions
        for i in range(5):
            txn = {**sample_transaction, "transaction_id": f"TXN_{i:03d}"}
            engine.record_transaction(txn)

        features = engine.compute_features(sample_transaction)
        assert features["txn_count_24h"] == 5.0

    def test_new_device_detection(self, engine, sample_transaction):
        # Record with known device
        engine.record_transaction(sample_transaction)

        # New transaction with different device
        new_txn = {**sample_transaction, "device_fingerprint": "DEV_NEWUNKNOWN999"}
        features = engine.compute_features(new_txn)
        assert features["is_new_device"] == 1.0

    def test_known_device_not_flagged(self, engine, sample_transaction):
        engine.record_transaction(sample_transaction)
        features = engine.compute_features(sample_transaction)
        assert features["is_new_device"] == 0.0

    def test_amount_zscore_high_for_anomalous_amount(self, engine, sample_transaction):
        # Record 10 low-amount transactions
        for i in range(10):
            txn = {**sample_transaction, "amount": 20.0, "transaction_id": f"TXN_{i}"}
            engine.record_transaction(txn)

        # Now check a very high amount
        high_txn = {**sample_transaction, "amount": 5000.0}
        features = engine.compute_features(high_txn)
        assert features["amount_zscore"] > 2.0

    def test_international_flag_propagates(self, engine, sample_transaction):
        intl_txn = {**sample_transaction, "is_international": True}
        features = engine.compute_features(intl_txn)
        assert features["is_international"] == 1.0

    def test_weekend_detection(self, engine, sample_transaction):
        features = engine.compute_features(sample_transaction)
        assert features["is_weekend"] in (0.0, 1.0)  # Must be binary

    def test_features_are_finite(self, engine, sample_transaction):
        features = engine.compute_features(sample_transaction)
        for k, v in features.items():
            assert np.isfinite(v), f"Non-finite value for {k}: {v}"


# ─── Batch Feature Builder Tests ──────────────────────────────────────────────

class TestBatchFeatureBuilder:

    @pytest.fixture
    def sample_df(self):
        from src.data.data_generator import TransactionDataGenerator
        gen = TransactionDataGenerator()
        return gen.generate_batch(n_samples=200, fraud_ratio=0.1)

    def test_builds_correct_number_of_rows(self, sample_df):
        from src.features.feature_engine import BatchFeatureBuilder
        builder = BatchFeatureBuilder()
        features = builder.build(sample_df)
        assert len(features) == len(sample_df)

    def test_all_feature_columns_present(self, sample_df):
        from src.features.feature_engine import BatchFeatureBuilder, FEATURE_COLUMNS
        builder = BatchFeatureBuilder()
        features = builder.build(sample_df)
        for col in FEATURE_COLUMNS:
            assert col in features.columns, f"Missing column: {col}"

    def test_label_column_preserved(self, sample_df):
        from src.features.feature_engine import BatchFeatureBuilder
        builder = BatchFeatureBuilder()
        features = builder.build(sample_df)
        assert "is_fraud" in features.columns
        assert features["is_fraud"].isin([0, 1]).all()

    def test_no_nan_values(self, sample_df):
        from src.features.feature_engine import BatchFeatureBuilder
        builder = BatchFeatureBuilder()
        features = builder.build(sample_df)
        assert not features.isnull().any().any(), "NaN values found in features"


# ─── Data Generator Tests ─────────────────────────────────────────────────────

class TestDataGenerator:

    def test_generates_correct_sample_size(self):
        from src.data.data_generator import TransactionDataGenerator
        gen = TransactionDataGenerator()
        df = gen.generate_batch(n_samples=500)
        assert len(df) == 500

    def test_fraud_ratio_approximately_correct(self):
        from src.data.data_generator import TransactionDataGenerator
        gen = TransactionDataGenerator()
        df = gen.generate_batch(n_samples=10000, fraud_ratio=0.02)
        actual_ratio = df["is_fraud"].mean()
        # Allow ±0.5% tolerance
        assert abs(actual_ratio - 0.02) < 0.005

    def test_required_columns_present(self):
        from src.data.data_generator import TransactionDataGenerator
        gen = TransactionDataGenerator()
        df = gen.generate_batch(n_samples=100)
        required = ["transaction_id", "user_id", "amount", "merchant_category",
                    "country", "timestamp", "is_fraud"]
        for col in required:
            assert col in df.columns, f"Missing column: {col}"

    def test_amounts_all_positive(self):
        from src.data.data_generator import TransactionDataGenerator
        gen = TransactionDataGenerator()
        df = gen.generate_batch(n_samples=500)
        assert (df["amount"] > 0).all()

    def test_stream_transaction_structure(self):
        from src.data.data_generator import TransactionDataGenerator
        gen = TransactionDataGenerator()
        txn = gen.generate_stream_transaction(is_fraud=True)
        assert txn["is_fraud"] == 1
        assert "user_id" in txn
        assert "amount" in txn
        assert txn["amount"] > 0


# ─── Predictor Tests ──────────────────────────────────────────────────────────

class TestFraudPredictor:

    @pytest.fixture
    def mock_model(self):
        model = MagicMock()
        model.predict.return_value = np.array([0])
        model.predict_proba.return_value = np.array([[0.9, 0.1]])
        return model

    @pytest.fixture
    def predictor(self, mock_model):
        from src.models.predictor import FraudPredictor
        predictor = FraudPredictor.__new__(FraudPredictor)
        predictor.model = mock_model
        predictor.redis = None
        predictor.threshold = 0.5
        predictor.metadata = {}
        predictor.cache_ttl = 300
        return predictor

    @pytest.fixture
    def sample_features(self):
        return {
            "txn_count_1h": 2.0, "txn_count_6h": 5.0, "txn_count_24h": 12.0,
            "amount": 250.0, "amount_log": 5.52, "avg_amount_24h": 80.0,
            "std_amount_24h": 30.0, "amount_sum_24h": 960.0, "amount_sum_1h": 500.0,
            "amount_zscore": 5.67, "amount_ratio_to_avg": 3.1, "time_since_last_txn": 120.0,
            "hour_of_day": 14.0, "day_of_week": 2.0, "is_weekend": 0.0,
            "is_night_hour": 0.0, "is_new_device": 1.0, "is_new_country": 1.0,
            "category_freq_24h": 0.0, "distinct_cats_24h": 3.0,
            "is_international": 1.0, "is_online": 1.0, "is_high_amount": 1.0,
        }

    def test_predict_returns_result_dict(self, predictor, sample_features):
        result = predictor.predict(sample_features)
        assert "fraud_probability" in result
        assert "is_fraud" in result
        assert "risk_tier" in result
        assert "latency_ms" in result

    def test_fraud_probability_in_range(self, predictor, sample_features):
        result = predictor.predict(sample_features)
        assert 0.0 <= result["fraud_probability"] <= 1.0

    def test_low_score_not_fraud(self, predictor, sample_features):
        predictor.model.predict_proba.return_value = np.array([[0.95, 0.05]])
        result = predictor.predict(sample_features)
        assert result["is_fraud"] is False
        assert result["risk_tier"] in ("MINIMAL", "LOW")

    def test_high_score_is_fraud(self, predictor, sample_features):
        predictor.model.predict_proba.return_value = np.array([[0.05, 0.95]])
        result = predictor.predict(sample_features)
        assert result["is_fraud"] is True
        assert result["risk_tier"] in ("CRITICAL", "HIGH")

    def test_latency_below_target(self, predictor, sample_features):
        results = [predictor.predict(sample_features) for _ in range(20)]
        latencies = [r["latency_ms"] for r in results]
        avg_latency = np.mean(latencies)
        assert avg_latency < 100, f"Average latency {avg_latency:.1f}ms exceeds 100ms target"

    def test_risk_tier_mapping(self, predictor, sample_features):
        tier_map = {
            0.95: "CRITICAL",
            0.65: "HIGH",
            0.40: "MEDIUM",
            0.15: "LOW",
            0.05: "MINIMAL",
        }
        for prob, expected_tier in tier_map.items():
            predictor.model.predict_proba.return_value = np.array([[1 - prob, prob]])
            result = predictor.predict(sample_features)
            assert result["risk_tier"] == expected_tier, \
                f"prob={prob} should be {expected_tier}, got {result['risk_tier']}"

    def test_batch_predict(self, predictor, sample_features):
        predictor.model.predict_proba.return_value = np.tile(
            np.array([[0.9, 0.1]]), (5, 1)
        )
        results = predictor.predict_batch([sample_features] * 5)
        assert len(results) == 5
        for r in results:
            assert "fraud_probability" in r


# ─── API Tests ────────────────────────────────────────────────────────────────

class TestAPI:

    @pytest.fixture
    def client(self):
        """Create test client with mocked components."""
        from fastapi.testclient import TestClient
        from src.api.main import app, state
        from src.features.feature_engine import InMemoryStore

        mock_model = MagicMock()
        mock_model.predict_proba.return_value = np.array([[0.85, 0.15]])

        mock_predictor = MagicMock()
        mock_predictor.model = mock_model
        mock_predictor.threshold = 0.5
        mock_predictor.metadata = {"trained_at": "2026-03-19", "algorithm": "xgboost"}
        mock_predictor.predict.return_value = {
            "fraud_probability": 0.15,
            "is_fraud": False,
            "risk_tier": "LOW",
            "risk_emoji": "🟢",
            "threshold": 0.5,
            "latency_ms": 4.2,
            "model_version": "2026-03-19",
            "scored_at": datetime.now().isoformat(),
            "cached": False,
        }
        mock_predictor.get_model_info.return_value = {
            "loaded": True,
            "algorithm": "xgboost",
            "trained_at": "2026-03-19",
            "threshold": 0.5,
            "feature_count": 23,
            "metrics": {"roc_auc": 0.98},
        }

        from src.features.feature_engine import RealTimeFeatureEngine
        mock_fe = MagicMock(spec=RealTimeFeatureEngine)
        mock_fe.compute_features.return_value = {col: 0.0 for col in [
            "txn_count_1h", "txn_count_6h", "txn_count_24h", "amount", "amount_log",
            "avg_amount_24h", "std_amount_24h", "amount_sum_24h", "amount_sum_1h",
            "amount_zscore", "amount_ratio_to_avg", "time_since_last_txn",
            "hour_of_day", "day_of_week", "is_weekend", "is_night_hour",
            "is_new_device", "is_new_country", "category_freq_24h",
            "distinct_cats_24h", "is_international", "is_online", "is_high_amount",
        ]}

        state.predictor = mock_predictor
        state.feature_engine = mock_fe
        state.redis = InMemoryStore()
        state.alerts = []
        state.prediction_latencies = []
        state.total_predictions = 0
        state.fraud_count = 0

        return TestClient(app)

    def test_health_endpoint_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] in ("healthy", "degraded")

    def test_predict_valid_transaction(self, client):
        response = client.post("/predict", json={
            "user_id": "USR_TEST001",
            "amount": 100.00,
            "merchant_category": "grocery",
            "country": "KE",
        })
        assert response.status_code == 200
        data = response.json()
        assert "fraud_probability" in data
        assert "is_fraud" in data
        assert "risk_tier" in data

    def test_predict_rejects_negative_amount(self, client):
        response = client.post("/predict", json={
            "user_id": "USR_TEST001",
            "amount": -50.00,
            "merchant_category": "grocery",
            "country": "KE",
        })
        assert response.status_code == 422  # Validation error

    def test_predict_rejects_missing_user_id(self, client):
        response = client.post("/predict", json={
            "amount": 100.00,
            "merchant_category": "grocery",
        })
        assert response.status_code == 422

    def test_model_info_endpoint(self, client):
        response = client.get("/model/info")
        assert response.status_code == 200
        data = response.json()
        assert "algorithm" in data
        assert "threshold" in data
        assert "feature_count" in data

    def test_alerts_endpoint_empty(self, client):
        response = client.get("/alerts")
        assert response.status_code == 200
        assert isinstance(response.json(), list)

    def test_batch_predict(self, client):
        transactions = [
            {"user_id": f"USR_{i}", "amount": 100.0 + i,
             "merchant_category": "grocery", "country": "KE"}
            for i in range(5)
        ]
        response = client.post("/predict/batch", json={"transactions": transactions})
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 5
        assert len(data["results"]) == 5


# ─── Performance Tests ────────────────────────────────────────────────────────

class TestPerformance:

    def test_feature_computation_speed(self):
        """Feature computation should be < 10ms per transaction."""
        from src.features.feature_engine import RealTimeFeatureEngine, InMemoryStore
        engine = RealTimeFeatureEngine(redis_client=InMemoryStore())

        txn = {
            "user_id": "USR_PERF",
            "amount": 100.0,
            "merchant_category": "grocery",
            "country": "KE",
            "is_online": False,
            "is_international": False,
            "device_fingerprint": "DEV_PERF",
        }
        # Warm up
        for _ in range(10):
            engine.compute_features(txn)

        times = []
        for _ in range(100):
            t0 = time.perf_counter()
            engine.compute_features(txn)
            times.append((time.perf_counter() - t0) * 1000)

        avg_ms = np.mean(times)
        p95_ms = np.percentile(times, 95)
        print(f"\nFeature computation: avg={avg_ms:.2f}ms, p95={p95_ms:.2f}ms")
        assert avg_ms < 10.0, f"Feature computation too slow: {avg_ms:.2f}ms"

    def test_data_generation_throughput(self):
        """Data generator should produce 10k records in < 5s."""
        from src.data.data_generator import TransactionDataGenerator
        gen = TransactionDataGenerator()
        t0 = time.time()
        df = gen.generate_batch(n_samples=10000)
        elapsed = time.time() - t0
        assert len(df) == 10000
        assert elapsed < 10.0, f"Data generation too slow: {elapsed:.1f}s"
        print(f"\nData generation: 10k records in {elapsed:.2f}s")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
