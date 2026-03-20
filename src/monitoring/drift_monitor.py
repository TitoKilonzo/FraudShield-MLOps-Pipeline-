"""
Data Drift Monitor using Evidently AI
Detects feature drift between training distribution and live production data
"""
import json
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    "txn_count_1h", "txn_count_6h", "txn_count_24h",
    "amount", "amount_log", "avg_amount_24h", "std_amount_24h",
    "amount_sum_24h", "amount_sum_1h", "amount_zscore",
    "amount_ratio_to_avg", "time_since_last_txn",
    "hour_of_day", "day_of_week", "is_weekend", "is_night_hour",
    "is_new_device", "is_new_country", "category_freq_24h",
    "distinct_cats_24h", "is_international", "is_online", "is_high_amount",
]


class DriftMonitor:
    """
    Monitors data drift between training reference data and production data.

    Uses Evidently AI when available, falls back to statistical tests
    (KS-test, PSI) if Evidently is not installed.
    """

    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        self.reference_data: Optional[pd.DataFrame] = None
        self.drift_threshold = self.config.get("monitoring", {}).get("drift_threshold", 0.1)
        self._load_reference_data()
        self._check_evidently()

    def _check_evidently(self) -> bool:
        try:
            import evidently  # noqa
            self._has_evidently = True
            logger.info("✅ Evidently AI available for drift detection")
        except ImportError:
            self._has_evidently = False
            logger.info("ℹ️  Evidently not installed, using KS-test fallback")
        return self._has_evidently

    def _load_reference_data(self) -> None:
        """Load training features as reference distribution."""
        features_path = Path("data/features.csv")
        if features_path.exists():
            self.reference_data = pd.read_csv(features_path)
            logger.info(f"Reference data loaded: {len(self.reference_data):,} rows")
        else:
            logger.warning("Reference features not found. Run train_model.py first.")
            self.reference_data = None

    def _generate_synthetic_current(self, n_samples: int = 500) -> pd.DataFrame:
        """
        Generate synthetic 'current' data for demo drift checks.
        Introduces slight drift in some features.
        """
        rng = np.random.RandomState(int(datetime.now().timestamp()) % 100000)
        if self.reference_data is not None:
            ref = self.reference_data[FEATURE_COLUMNS].sample(
                min(n_samples, len(self.reference_data)), random_state=42
            ).reset_index(drop=True)
            # Introduce drift in 3 features
            ref["amount"] = ref["amount"] * rng.uniform(1.0, 1.8, size=len(ref))
            ref["txn_count_24h"] = ref["txn_count_24h"] + rng.randint(0, 3, size=len(ref))
            ref["is_international"] = rng.binomial(1, 0.25, size=len(ref)).astype(float)
            return ref

        # Fallback: fully synthetic
        data = {}
        for col in FEATURE_COLUMNS:
            if col.startswith("is_") or col in ["is_weekend", "is_night_hour"]:
                data[col] = rng.binomial(1, 0.2, size=n_samples).astype(float)
            elif "count" in col:
                data[col] = rng.poisson(3, size=n_samples).astype(float)
            else:
                data[col] = rng.lognormal(4, 1.2, size=n_samples)
        return pd.DataFrame(data)

    def run_drift_check(self, current_data: Optional[pd.DataFrame] = None, n_samples: int = 500) -> Dict[str, Any]:
        """
        Run drift detection between reference and current data.

        Returns a dict with:
        - drift_detected (bool)
        - drifted_features (list)
        - dataset_drift_share (float)
        - details (per-feature stats)
        """
        if self.reference_data is None:
            return {
                "report_generated_at": datetime.now().isoformat(),
                "error": "Reference data not available. Train the model first.",
                "drift_detected": False,
                "drifted_features": [],
                "dataset_drift_share": 0.0,
                "details": {},
                "n_features_analyzed": 0,
            }

        current = current_data or self._generate_synthetic_current(n_samples)

        if self._has_evidently:
            return self._run_evidently_drift(current)
        else:
            return self._run_ks_drift(current)

    def _run_evidently_drift(self, current_data: pd.DataFrame) -> Dict[str, Any]:
        """Run Evidently AI DataDriftPreset report."""
        try:
            from evidently.report import Report
            from evidently.metric_presets import DataDriftPreset

            ref_sample = self.reference_data[FEATURE_COLUMNS].sample(
                min(1000, len(self.reference_data)), random_state=42
            )
            cur_sample = current_data[FEATURE_COLUMNS].head(1000)

            report = Report(metrics=[DataDriftPreset()])
            report.run(reference_data=ref_sample, current_data=cur_sample)

            result = report.as_dict()
            drift_metrics = result.get("metrics", [{}])[0].get("result", {})

            drifted_features = [
                feat for feat, info in drift_metrics.get("drift_by_columns", {}).items()
                if info.get("drift_detected", False)
            ]

            return {
                "report_generated_at": datetime.now().isoformat(),
                "engine": "evidently",
                "n_features_analyzed": len(FEATURE_COLUMNS),
                "drift_detected": drift_metrics.get("dataset_drift", False),
                "drifted_features": drifted_features,
                "dataset_drift_share": drift_metrics.get("share_of_drifted_columns", 0.0),
                "details": drift_metrics.get("drift_by_columns", {}),
            }
        except Exception as e:
            logger.error(f"Evidently drift check failed: {e}")
            return self._run_ks_drift(current_data)

    def _run_ks_drift(self, current_data: pd.DataFrame) -> Dict[str, Any]:
        """Kolmogorov-Smirnov test per feature as Evidently fallback."""
        from scipy import stats

        ref_sample = self.reference_data[FEATURE_COLUMNS].sample(
            min(1000, len(self.reference_data)), random_state=42
        )
        cur_sample = current_data[FEATURE_COLUMNS].head(1000)

        details = {}
        drifted = []

        for col in FEATURE_COLUMNS:
            ref_vals = ref_sample[col].dropna().values
            cur_vals = cur_sample[col].dropna().values if col in cur_sample.columns else ref_vals

            if len(ref_vals) == 0 or len(cur_vals) == 0:
                continue

            stat, p_value = stats.ks_2samp(ref_vals, cur_vals)
            is_drifted = p_value < 0.05 and stat > self.drift_threshold

            details[col] = {
                "ks_statistic": round(float(stat), 4),
                "p_value": round(float(p_value), 6),
                "drift_detected": is_drifted,
                "ref_mean": round(float(ref_vals.mean()), 4),
                "cur_mean": round(float(cur_vals.mean()), 4),
            }
            if is_drifted:
                drifted.append(col)

        drift_share = len(drifted) / len(FEATURE_COLUMNS)

        return {
            "report_generated_at": datetime.now().isoformat(),
            "engine": "ks_test",
            "n_features_analyzed": len(FEATURE_COLUMNS),
            "drift_detected": drift_share > self.drift_threshold,
            "drifted_features": drifted,
            "dataset_drift_share": round(drift_share, 4),
            "details": details,
        }

    def save_report(self, report: Dict, output_dir: str = "reports") -> str:
        """Save drift report as JSON."""
        Path(output_dir).mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = Path(output_dir) / f"drift_report_{ts}.json"
        with open(path, "w") as f:
            json.dump(report, f, indent=2)
        logger.info(f"Drift report saved: {path}")
        return str(path)
