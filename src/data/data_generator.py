"""
Synthetic Fraud Transaction Data Generator
Produces realistic transaction data with behavioral patterns
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import string
from typing import Dict, List, Tuple, Optional
import yaml
import os


def load_config() -> dict:
    config_path = os.path.join(os.path.dirname(__file__), "../../config/config.yaml")
    with open(config_path) as f:
        return yaml.safe_load(f)


MERCHANT_CATEGORIES = [
    "grocery", "restaurant", "gas_station", "online_retail", "electronics",
    "pharmacy", "travel", "entertainment", "clothing", "hotel",
    "atm_withdrawal", "crypto_exchange", "wire_transfer", "international"
]

FRAUD_PATTERNS = {
    "card_testing":      {"amount_range": (0.01, 5.00),   "freq_multiplier": 10,  "category": "online_retail"},
    "account_takeover":  {"amount_range": (500, 5000),    "freq_multiplier": 5,   "category": "wire_transfer"},
    "unusual_location":  {"amount_range": (100, 3000),    "freq_multiplier": 1,   "category": "international"},
    "late_night_atm":    {"amount_range": (200, 1000),    "freq_multiplier": 3,   "category": "atm_withdrawal"},
    "rapid_drain":       {"amount_range": (100, 2000),    "freq_multiplier": 8,   "category": "electronics"},
}


def generate_user_id() -> str:
    return "USR_" + "".join(random.choices(string.ascii_uppercase + string.digits, k=8))


def generate_transaction_id() -> str:
    return "TXN_" + "".join(random.choices(string.ascii_uppercase + string.digits, k=12))


def generate_ip_address(is_foreign: bool = False) -> str:
    if is_foreign:
        # Simulate foreign IPs
        return f"{random.randint(1,254)}.{random.randint(0,254)}.{random.randint(0,254)}.{random.randint(1,254)}"
    return f"192.168.{random.randint(0,255)}.{random.randint(1,254)}"


def generate_device_fingerprint(user_id: str, is_new_device: bool = False) -> str:
    if is_new_device:
        return "DEV_" + "".join(random.choices(string.ascii_uppercase + string.digits, k=16))
    # Deterministic per user (same device usually)
    seed = int(user_id.replace("USR_", ""), 36) % 1000000
    rng = np.random.RandomState(seed)
    chars = "".join(rng.choice(list(string.ascii_uppercase + string.digits), size=16))
    return "DEV_" + chars


class TransactionDataGenerator:
    """
    Generates synthetic transaction data with realistic fraud patterns.
    Supports both batch generation (training) and streaming (live simulation).
    """

    def __init__(self, config: Optional[dict] = None):
        self.config = config or load_config()
        self.rng = np.random.RandomState(self.config["data"]["random_state"])
        self.users: List[str] = [generate_user_id() for _ in range(2000)]
        self.user_spending_profiles = self._create_spending_profiles()

    def _create_spending_profiles(self) -> Dict[str, dict]:
        """Each user gets a spending profile: avg spend, preferred categories, activity times"""
        profiles = {}
        for user in self.users:
            profiles[user] = {
                "avg_daily_amount": self.rng.lognormal(5.5, 0.8),   # $10–$10k range
                "preferred_categories": self.rng.choice(
                    MERCHANT_CATEGORIES, size=self.rng.randint(2, 5), replace=False
                ).tolist(),
                "active_hours": self.rng.choice(range(7, 23), size=self.rng.randint(4, 8), replace=False).tolist(),
                "typical_location_country": self.rng.choice(
                    ["KE", "US", "GB", "NG", "ZA", "IN"], p=[0.4, 0.3, 0.1, 0.08, 0.07, 0.05]
                ),
            }
        return profiles

    def _generate_legitimate_transaction(self, user_id: str, timestamp: datetime) -> dict:
        profile = self.user_spending_profiles[user_id]

        # Amount based on profile with some noise
        amount = max(0.5, self.rng.lognormal(
            np.log(profile["avg_daily_amount"] * 0.3), 0.7
        ))

        category = self.rng.choice(
            profile["preferred_categories"] +
            self.rng.choice(MERCHANT_CATEGORIES, size=2).tolist()
        )

        return {
            "transaction_id": generate_transaction_id(),
            "user_id": user_id,
            "timestamp": timestamp.isoformat(),
            "amount": round(float(amount), 2),
            "merchant_category": category,
            "country": profile["typical_location_country"],
            "ip_address": generate_ip_address(is_foreign=False),
            "device_fingerprint": generate_device_fingerprint(user_id, is_new_device=False),
            "is_online": category in ["online_retail", "crypto_exchange"],
            "is_international": False,
            "hour_of_day": timestamp.hour,
            "day_of_week": timestamp.weekday(),
            "is_fraud": 0,
            "fraud_type": None,
        }

    def _generate_fraudulent_transaction(self, user_id: str, timestamp: datetime) -> dict:
        fraud_type = self.rng.choice(list(FRAUD_PATTERNS.keys()))
        pattern = FRAUD_PATTERNS[fraud_type]

        amount = self.rng.uniform(*pattern["amount_range"])

        return {
            "transaction_id": generate_transaction_id(),
            "user_id": user_id,
            "timestamp": timestamp.isoformat(),
            "amount": round(float(amount), 2),
            "merchant_category": pattern["category"],
            "country": self.rng.choice(["CN", "RU", "BR", "NG", "UA", "RO"]),
            "ip_address": generate_ip_address(is_foreign=True),
            "device_fingerprint": generate_device_fingerprint(user_id, is_new_device=True),
            "is_online": True,
            "is_international": True,
            "hour_of_day": timestamp.hour,
            "day_of_week": timestamp.weekday(),
            "is_fraud": 1,
            "fraud_type": fraud_type,
        }

    def generate_batch(self, n_samples: Optional[int] = None, fraud_ratio: Optional[float] = None) -> pd.DataFrame:
        """Generate a full labeled dataset for model training"""
        n_samples = n_samples or self.config["data"]["n_samples"]
        fraud_ratio = fraud_ratio or self.config["data"]["fraud_ratio"]

        n_fraud = int(n_samples * fraud_ratio)
        n_legit = n_samples - n_fraud

        start_date = datetime.now() - timedelta(days=90)
        transactions = []

        # Legitimate transactions
        for _ in range(n_legit):
            user = self.rng.choice(self.users)
            days_offset = self.rng.uniform(0, 90)
            hour = int(self.rng.choice(
                self.user_spending_profiles[user]["active_hours"]
            ))
            ts = start_date + timedelta(days=float(days_offset), hours=hour)
            transactions.append(self._generate_legitimate_transaction(user, ts))

        # Fraudulent transactions
        for _ in range(n_fraud):
            user = self.rng.choice(self.users)
            days_offset = self.rng.uniform(0, 90)
            hour = int(self.rng.randint(0, 24))
            ts = start_date + timedelta(days=float(days_offset), hours=hour)
            transactions.append(self._generate_fraudulent_transaction(user, ts))

        df = pd.DataFrame(transactions)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)
        return df

    def generate_stream_transaction(self, is_fraud: bool = False) -> dict:
        """Generate a single transaction for live stream simulation"""
        user = random.choice(self.users)
        ts = datetime.now()
        if is_fraud:
            return self._generate_fraudulent_transaction(user, ts)
        return self._generate_legitimate_transaction(user, ts)

    def save_dataset(self, output_path: str = "data/transactions.csv") -> str:
        """Generate and save dataset to disk"""
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        df = self.generate_batch()
        df.to_csv(output_path, index=False)
        fraud_count = df["is_fraud"].sum()
        total = len(df)
        print(f"✅ Dataset saved: {total:,} transactions | {fraud_count:,} fraud ({fraud_count/total*100:.2f}%)")
        print(f"   Path: {output_path}")
        return output_path


if __name__ == "__main__":
    gen = TransactionDataGenerator()
    gen.save_dataset("data/transactions.csv")
