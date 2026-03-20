"""
Real-Time Feature Engineering Engine
Computes sliding-window features for fraud detection using Redis as the
feature store. Falls back to in-memory storage when Redis is unavailable.
"""
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import hashlib
import logging

logger = logging.getLogger(__name__)


# ── In-memory fallback when Redis isn't running ─────────────────────────────
class InMemoryStore:
    """Thread-unsafe in-memory store, suitable for dev/testing only."""
    def __init__(self):
        self._data: Dict[str, Any] = {}

    def get(self, key: str) -> Optional[str]:
        return self._data.get(key)

    def set(self, key: str, value: str, ex: int = None):
        self._data[key] = value

    def rpush(self, key: str, *values):
        if key not in self._data:
            self._data[key] = []
        for v in values:
            self._data[key].append(v)

    def lrange(self, key: str, start: int, end: int) -> List[str]:
        lst = self._data.get(key, [])
        if end == -1:
            return lst[start:]
        return lst[start:end + 1]

    def expire(self, key: str, seconds: int):
        pass  # No-op for in-memory store

    def exists(self, key: str) -> bool:
        return key in self._data


def get_redis_client(config: dict):
    """Return a Redis client (real or fake depending on config)."""
    use_fake = config.get("redis", {}).get("use_fake", True)
    if use_fake:
        try:
            import fakeredis
            return fakeredis.FakeRedis(decode_responses=True)
        except ImportError:
            logger.warning("fakeredis not installed, using in-memory store")
            return InMemoryStore()
    else:
        import redis
        return redis.Redis(
            host=config["redis"]["host"],
            port=config["redis"]["port"],
            db=config["redis"]["db"],
            decode_responses=True,
        )


# ── Feature Engine ───────────────────────────────────────────────────────────

class RealTimeFeatureEngine:
    """
    Computes sliding-window and behavioral features for each transaction.

    Features computed:
        Velocity:
            - txn_count_1h, txn_count_6h, txn_count_24h
            - amount_sum_24h, amount_sum_1h
        Statistical:
            - avg_amount_24h, std_amount_24h
            - amount_zscore (vs user's 24h history)
            - amount_ratio_to_avg
        Temporal:
            - time_since_last_txn (seconds)
            - is_weekend, is_night_hour
        Behavioral:
            - is_new_country, is_new_device
            - category_frequency (how often this merchant category appears)
        Risk Signals:
            - is_international
            - is_online
            - is_high_amount (relative to user's avg)
    """

    def __init__(self, redis_client=None, config: Optional[dict] = None):
        self.redis = redis_client or InMemoryStore()
        self.config = config or {}
        self.window_hours = self.config.get("features", {}).get("window_hours", 24)
        self.min_history = self.config.get("features", {}).get("min_history_size", 2)

    # ── Redis Key Helpers ────────────────────────────────────────────────────

    def _txn_key(self, user_id: str) -> str:
        return f"txn_history:{user_id}"

    def _device_key(self, user_id: str) -> str:
        return f"devices:{user_id}"

    def _country_key(self, user_id: str) -> str:
        return f"countries:{user_id}"

    # ── History Management ───────────────────────────────────────────────────

    def record_transaction(self, transaction: dict) -> None:
        """Store a transaction in the feature store for future lookups."""
        user_id = transaction["user_id"]
        record = json.dumps({
            "timestamp": transaction.get("timestamp", datetime.now().isoformat()),
            "amount": float(transaction.get("amount", 0)),
            "merchant_category": transaction.get("merchant_category", "unknown"),
            "country": transaction.get("country", "KE"),
            "device_fingerprint": transaction.get("device_fingerprint", ""),
        })
        ttl = int(self.window_hours * 3600 * 1.5)

        # Push to transaction history list
        self.redis.rpush(self._txn_key(user_id), record)
        self.redis.expire(self._txn_key(user_id), ttl)

        # Track known devices & countries
        device = transaction.get("device_fingerprint", "")
        country = transaction.get("country", "")
        if device:
            self.redis.rpush(self._device_key(user_id), device)
            self.redis.expire(self._device_key(user_id), 86400 * 30)
        if country:
            self.redis.rpush(self._country_key(user_id), country)
            self.redis.expire(self._country_key(user_id), 86400 * 30)

    def get_recent_transactions(self, user_id: str, hours: int = 24) -> List[dict]:
        """Retrieve transactions within the last N hours from feature store."""
        raw = self.redis.lrange(self._txn_key(user_id), 0, -1)
        cutoff = datetime.now() - timedelta(hours=hours)
        result = []
        for item in raw:
            try:
                record = json.loads(item)
                ts = datetime.fromisoformat(record["timestamp"])
                if ts >= cutoff:
                    result.append(record)
            except (json.JSONDecodeError, KeyError, ValueError):
                continue
        return result

    def get_known_devices(self, user_id: str) -> List[str]:
        return self.redis.lrange(self._device_key(user_id), 0, -1) or []

    def get_known_countries(self, user_id: str) -> List[str]:
        return self.redis.lrange(self._country_key(user_id), 0, -1) or []

    # ── Core Feature Computation ─────────────────────────────────────────────

    def compute_features(self, transaction: dict) -> Dict[str, float]:
        """
        Main entry point. Given a raw transaction dict, return a feature vector.

        Args:
            transaction: dict with keys: user_id, amount, timestamp,
                         merchant_category, country, device_fingerprint,
                         is_online, is_international

        Returns:
            dict of feature_name → float value
        """
        user_id = transaction.get("user_id", "UNKNOWN")
        amount = float(transaction.get("amount", 0))
        now = datetime.now()

        # Pull history windows
        txns_24h = self.get_recent_transactions(user_id, hours=24)
        txns_6h  = self.get_recent_transactions(user_id, hours=6)
        txns_1h  = self.get_recent_transactions(user_id, hours=1)

        amounts_24h = [t["amount"] for t in txns_24h] or [0]
        avg_amount_24h = float(np.mean(amounts_24h))
        std_amount_24h = float(np.std(amounts_24h)) if len(amounts_24h) > 1 else 1.0

        # Z-score of current amount vs 24h history
        amount_zscore = ((amount - avg_amount_24h) / std_amount_24h
                         if std_amount_24h > 0 else 0.0)

        # Time since last transaction
        time_since_last = self._time_since_last(txns_24h, now)

        # Behavioral signals
        known_devices = set(self.get_known_devices(user_id))
        known_countries = set(self.get_known_countries(user_id))
        current_device = transaction.get("device_fingerprint", "")
        current_country = transaction.get("country", "")

        is_new_device  = 1.0 if (current_device and current_device not in known_devices) else 0.0
        is_new_country = 1.0 if (current_country and current_country not in known_countries) else 0.0

        # Category frequency in last 24h
        category = transaction.get("merchant_category", "")
        cat_count = sum(1 for t in txns_24h if t.get("merchant_category") == category)

        # Amount ratio to user average
        amount_ratio = (amount / avg_amount_24h) if avg_amount_24h > 0 else 1.0

        features: Dict[str, float] = {
            # Velocity features
            "txn_count_1h":      float(len(txns_1h)),
            "txn_count_6h":      float(len(txns_6h)),
            "txn_count_24h":     float(len(txns_24h)),

            # Amount features
            "amount":            amount,
            "amount_log":        float(np.log1p(amount)),
            "avg_amount_24h":    avg_amount_24h,
            "std_amount_24h":    std_amount_24h,
            "amount_sum_24h":    float(sum(amounts_24h)),
            "amount_sum_1h":     float(sum(t["amount"] for t in txns_1h)),
            "amount_zscore":     float(np.clip(amount_zscore, -10, 10)),
            "amount_ratio_to_avg": float(np.clip(amount_ratio, 0, 100)),

            # Temporal features
            "time_since_last_txn": time_since_last,
            "hour_of_day":       float(now.hour),
            "day_of_week":       float(now.weekday()),
            "is_weekend":        1.0 if now.weekday() >= 5 else 0.0,
            "is_night_hour":     1.0 if now.hour < 6 or now.hour >= 22 else 0.0,

            # Behavioral features
            "is_new_device":     is_new_device,
            "is_new_country":    is_new_country,
            "category_freq_24h": float(cat_count),
            "distinct_cats_24h": float(len(set(t.get("merchant_category","") for t in txns_24h))),

            # Risk signal features
            "is_international":  1.0 if transaction.get("is_international", False) else 0.0,
            "is_online":         1.0 if transaction.get("is_online", False) else 0.0,
            "is_high_amount":    1.0 if amount > avg_amount_24h * 3 else 0.0,
        }
        return features

    def _time_since_last(self, recent_txns: List[dict], now: datetime) -> float:
        """Return seconds since the most recent transaction, or 86400 if none."""
        if not recent_txns:
            return 86400.0
        try:
            timestamps = [
                datetime.fromisoformat(t["timestamp"]) for t in recent_txns
            ]
            last_ts = max(timestamps)
            delta = (now - last_ts).total_seconds()
            return float(max(0, delta))
        except Exception:
            return 86400.0


# ── Batch Feature Builder (for training) ────────────────────────────────────

class BatchFeatureBuilder:
    """
    Computes features for an entire historical dataset.
    Uses rolling/expanding window calculations via pandas — no Redis required.
    """

    FEATURE_COLUMNS = [
        "txn_count_1h", "txn_count_6h", "txn_count_24h",
        "amount", "amount_log", "avg_amount_24h", "std_amount_24h",
        "amount_sum_24h", "amount_sum_1h", "amount_zscore",
        "amount_ratio_to_avg", "time_since_last_txn",
        "hour_of_day", "day_of_week", "is_weekend", "is_night_hour",
        "is_new_device", "is_new_country", "category_freq_24h",
        "distinct_cats_24h", "is_international", "is_online", "is_high_amount",
    ]

    def build(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Build features from a sorted transaction DataFrame.

        Args:
            df: DataFrame with columns from data_generator (must be sorted by timestamp)

        Returns:
            DataFrame with feature columns appended + 'is_fraud' label
        """
        df = df.copy().sort_values("timestamp").reset_index(drop=True)
        df["timestamp"] = pd.to_datetime(df["timestamp"])

        feature_rows = []
        for user_id, group in df.groupby("user_id", sort=False):
            group = group.sort_values("timestamp").reset_index(drop=True)
            rows = self._compute_user_features(group)
            feature_rows.extend(rows)

        features_df = pd.DataFrame(feature_rows)
        return features_df

    def _compute_user_features(self, group: pd.DataFrame) -> List[dict]:
        rows = []
        for i, row in group.iterrows():
            now = row["timestamp"]
            history = group[group["timestamp"] < now]

            # Window slices
            h24 = history[history["timestamp"] >= now - timedelta(hours=24)]
            h6  = history[history["timestamp"] >= now - timedelta(hours=6)]
            h1  = history[history["timestamp"] >= now - timedelta(hours=1)]

            amounts_24h = h24["amount"].tolist() or [0]
            avg_24h = float(np.mean(amounts_24h))
            std_24h = float(np.std(amounts_24h)) if len(amounts_24h) > 1 else 1.0
            amount  = float(row["amount"])
            zscore  = (amount - avg_24h) / std_24h if std_24h > 0 else 0.0

            # Time since last
            if len(history) > 0:
                last_ts = history["timestamp"].max()
                time_since = (now - last_ts).total_seconds()
            else:
                time_since = 86400.0

            # Behavioral
            known_devices  = set(history["device_fingerprint"].tolist())
            known_countries = set(history["country"].tolist())

            cat = row.get("merchant_category", "")
            cat_count = int((h24["merchant_category"] == cat).sum())

            feat = {
                "txn_count_1h":       len(h1),
                "txn_count_6h":       len(h6),
                "txn_count_24h":      len(h24),
                "amount":             amount,
                "amount_log":         float(np.log1p(amount)),
                "avg_amount_24h":     avg_24h,
                "std_amount_24h":     std_24h,
                "amount_sum_24h":     float(h24["amount"].sum()),
                "amount_sum_1h":      float(h1["amount"].sum()),
                "amount_zscore":      float(np.clip(zscore, -10, 10)),
                "amount_ratio_to_avg": float(np.clip(amount / avg_24h if avg_24h > 0 else 1, 0, 100)),
                "time_since_last_txn": float(time_since),
                "hour_of_day":        float(now.hour),
                "day_of_week":        float(now.weekday()),
                "is_weekend":         1.0 if now.weekday() >= 5 else 0.0,
                "is_night_hour":      1.0 if now.hour < 6 or now.hour >= 22 else 0.0,
                "is_new_device":      1.0 if row["device_fingerprint"] not in known_devices else 0.0,
                "is_new_country":     1.0 if row["country"] not in known_countries else 0.0,
                "category_freq_24h":  float(cat_count),
                "distinct_cats_24h":  float(h24["merchant_category"].nunique()),
                "is_international":   1.0 if row.get("is_international", False) else 0.0,
                "is_online":          1.0 if row.get("is_online", False) else 0.0,
                "is_high_amount":     1.0 if amount > avg_24h * 3 else 0.0,
                # Label
                "is_fraud":           int(row.get("is_fraud", 0)),
                "transaction_id":     row.get("transaction_id", ""),
                "user_id":            row["user_id"],
            }
            rows.append(feat)
        return rows
