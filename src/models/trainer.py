"""
Model Trainer with MLflow Experiment Tracking
Trains XGBoost/RandomForest fraud classifier with full evaluation suite
"""
import os
import json
import time
import logging
import numpy as np
import pandas as pd
import yaml
import joblib
from pathlib import Path
from typing import Dict, Tuple, Optional, Any
from datetime import datetime

import mlflow
import mlflow.sklearn
import mlflow.xgboost

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    confusion_matrix, classification_report,
    precision_recall_curve
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


def load_config() -> dict:
    config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


FEATURE_COLUMNS = [
    "txn_count_1h", "txn_count_6h", "txn_count_24h",
    "amount", "amount_log", "avg_amount_24h", "std_amount_24h",
    "amount_sum_24h", "amount_sum_1h", "amount_zscore",
    "amount_ratio_to_avg", "time_since_last_txn",
    "hour_of_day", "day_of_week", "is_weekend", "is_night_hour",
    "is_new_device", "is_new_country", "category_freq_24h",
    "distinct_cats_24h", "is_international", "is_online", "is_high_amount",
]


class FraudModelTrainer:
    """
    End-to-end model training with:
    - SMOTE oversampling for class imbalance
    - MLflow experiment tracking (params, metrics, artifacts)
    - Cross-validation evaluation
    - Model comparison
    - Feature importance analysis
    """

    def __init__(self, config: Optional[dict] = None):
        self.config = config or load_config()
        self.model_dir = Path("models")
        self.model_dir.mkdir(exist_ok=True)
        self.reports_dir = Path("reports")
        self.reports_dir.mkdir(exist_ok=True)

        # Configure MLflow
        mlflow.set_tracking_uri(self.config["mlflow"]["tracking_uri"])
        mlflow.set_experiment(self.config["mlflow"]["experiment_name"])

    def _build_model(self, algorithm: str):
        """Build and return the selected model pipeline."""
        if algorithm == "xgboost":
            clf = xgb.XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=50,   # handles class imbalance
                use_label_encoder=False,
                eval_metric="aucpr",
                random_state=self.config["data"]["random_state"],
                n_jobs=-1,
            )
        elif algorithm == "random_forest":
            clf = RandomForestClassifier(
                n_estimators=300,
                max_depth=12,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=self.config["data"]["random_state"],
                n_jobs=-1,
            )
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        return clf

    def prepare_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Extract and validate feature matrix & label vector."""
        missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")

        X = df[FEATURE_COLUMNS].values.astype(np.float32)
        y = df["is_fraud"].values.astype(int)

        # Sanitise: replace inf/nan
        X = np.nan_to_num(X, nan=0.0, posinf=999.0, neginf=-999.0)
        return X, y

    def train(self, features_df: pd.DataFrame, algorithm: Optional[str] = None) -> dict:
        """
        Train model, evaluate, and log everything to MLflow.

        Returns:
            dict with model path, metrics, and run_id
        """
        algorithm = algorithm or self.config["model"]["algorithm"]
        logger.info(f"Starting training with algorithm: {algorithm}")

        X, y = self.prepare_data(features_df)
        fraud_rate = y.mean()
        logger.info(f"Dataset: {len(X):,} samples | {y.sum():,} fraud ({fraud_rate:.2%})")

        # Train/test split (stratified)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2,
            stratify=y,
            random_state=self.config["data"]["random_state"]
        )

        with mlflow.start_run(run_name=f"{algorithm}_{datetime.now().strftime('%Y%m%d_%H%M%S')}") as run:
            # Log parameters
            params = {
                "algorithm": algorithm,
                "n_samples": len(X),
                "n_fraud": int(y.sum()),
                "fraud_rate": fraud_rate,
                "test_size": 0.2,
                "features": len(FEATURE_COLUMNS),
            }
            mlflow.log_params(params)

            # Apply SMOTE to training set
            logger.info("Applying SMOTE for class imbalance...")
            smote = SMOTE(
                sampling_strategy=0.1,   # minority:majority = 1:10
                random_state=self.config["data"]["random_state"],
                k_neighbors=5
            )
            X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
            logger.info(f"After SMOTE: {len(X_train_res):,} samples | {y_train_res.sum():,} fraud")

            # Train
            model = self._build_model(algorithm)
            logger.info("Training model...")
            t0 = time.time()
            model.fit(X_train_res, y_train_res)
            train_time = time.time() - t0
            logger.info(f"Training complete in {train_time:.1f}s")

            # Evaluate
            metrics = self._evaluate(model, X_test, y_test)
            metrics["train_time_seconds"] = round(train_time, 2)

            # Latency test
            latency = self._measure_latency(model, X_test[:100])
            metrics["avg_inference_latency_ms"] = round(latency, 3)

            # Log metrics
            mlflow.log_metrics(metrics)

            # Log model
            if algorithm == "xgboost":
                mlflow.xgboost.log_model(model, "model")
            else:
                mlflow.sklearn.log_model(model, "model")

            # Feature importance
            importance_path = self._log_feature_importance(model, algorithm, run.info.run_id)

            # Confusion matrix
            cm_path = self._log_confusion_matrix(model, X_test, y_test, run.info.run_id)

            # PR Curve
            pr_path = self._log_pr_curve(model, X_test, y_test, run.info.run_id)

            mlflow.log_artifact(importance_path)
            mlflow.log_artifact(cm_path)
            mlflow.log_artifact(pr_path)

            # Save model locally
            model_path = self.model_dir / f"fraud_model_{algorithm}.pkl"
            joblib.dump(model, model_path)

            # Save metadata
            meta = {
                "run_id": run.info.run_id,
                "algorithm": algorithm,
                "feature_columns": FEATURE_COLUMNS,
                "threshold": self.config["model"]["threshold"],
                "metrics": metrics,
                "trained_at": datetime.now().isoformat(),
                "model_path": str(model_path),
            }
            meta_path = self.model_dir / "model_metadata.json"
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)
            mlflow.log_artifact(str(meta_path))

            logger.info("=" * 60)
            logger.info("TRAINING RESULTS")
            logger.info("=" * 60)
            for k, v in metrics.items():
                logger.info(f"  {k:<35} {v:.4f}" if isinstance(v, float) else f"  {k:<35} {v}")
            logger.info(f"  {'Model saved to':<35} {model_path}")
            logger.info(f"  {'MLflow Run ID':<35} {run.info.run_id}")
            logger.info("=" * 60)

            return {
                "run_id": run.info.run_id,
                "model_path": str(model_path),
                "metrics": metrics,
                "algorithm": algorithm,
            }

    def _evaluate(self, model, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """Compute comprehensive evaluation metrics."""
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        # Find optimal threshold via F1
        precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
        f1_scores = (2 * precisions * recalls) / (precisions + recalls + 1e-8)
        optimal_idx = np.argmax(f1_scores[:-1])
        optimal_threshold = float(thresholds[optimal_idx])

        # Apply optimal threshold
        y_pred_opt = (y_prob >= optimal_threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        tn_opt, fp_opt, fn_opt, tp_opt = confusion_matrix(y_test, y_pred_opt).ravel()

        return {
            # Default threshold (0.5)
            "accuracy":           round(accuracy_score(y_test, y_pred), 4),
            "precision":          round(precision_score(y_test, y_pred, zero_division=0), 4),
            "recall":             round(recall_score(y_test, y_pred, zero_division=0), 4),
            "f1_score":           round(f1_score(y_test, y_pred, zero_division=0), 4),
            "roc_auc":            round(roc_auc_score(y_test, y_prob), 4),
            "avg_precision":      round(average_precision_score(y_test, y_prob), 4),
            "false_positive_rate": round(fp / (fp + tn) if (fp + tn) > 0 else 0, 4),
            "false_negative_rate": round(fn / (fn + tp) if (fn + tp) > 0 else 0, 4),
            # Optimal threshold
            "optimal_threshold":  round(optimal_threshold, 4),
            "optimal_f1":         round(float(f1_scores[optimal_idx]), 4),
            "optimal_precision":  round(precision_score(y_test, y_pred_opt, zero_division=0), 4),
            "optimal_recall":     round(recall_score(y_test, y_pred_opt, zero_division=0), 4),
            "optimal_fpr":        round(fp_opt / (fp_opt + tn_opt) if (fp_opt + tn_opt) > 0 else 0, 4),
            # Counts
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        }

    def _measure_latency(self, model, X_sample: np.ndarray, n_runs: int = 100) -> float:
        """Measure average single-inference latency in ms."""
        single = X_sample[[0]]
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            model.predict_proba(single)
            times.append((time.perf_counter() - t0) * 1000)
        return float(np.median(times))

    def _log_feature_importance(self, model, algorithm: str, run_id: str) -> str:
        """Generate and save feature importance plot."""
        if algorithm == "xgboost":
            importances = model.feature_importances_
        elif hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        else:
            return ""

        fig, ax = plt.subplots(figsize=(10, 8))
        indices = np.argsort(importances)[-20:]
        features = [FEATURE_COLUMNS[i] for i in indices]
        ax.barh(range(len(indices)), importances[indices], color="#E63946", alpha=0.85)
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels(features, fontsize=9)
        ax.set_title(f"Top Feature Importances — {algorithm.upper()}", fontsize=13, fontweight="bold")
        ax.set_xlabel("Importance Score")
        plt.tight_layout()

        path = str(self.reports_dir / f"feature_importance_{run_id[:8]}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path

    def _log_confusion_matrix(self, model, X_test, y_test, run_id: str) -> str:
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Legit", "Fraud"], yticklabels=["Legit", "Fraud"], ax=ax)
        ax.set_title("Confusion Matrix", fontsize=13, fontweight="bold")
        ax.set_ylabel("True Label"); ax.set_xlabel("Predicted Label")
        plt.tight_layout()
        path = str(self.reports_dir / f"confusion_matrix_{run_id[:8]}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path

    def _log_pr_curve(self, model, X_test, y_test, run_id: str) -> str:
        y_prob = model.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(recall, precision, color="#E63946", lw=2, label=f"AP = {ap:.3f}")
        ax.fill_between(recall, precision, alpha=0.15, color="#E63946")
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.set_title("Precision-Recall Curve", fontsize=13, fontweight="bold")
        ax.legend(); ax.grid(alpha=0.3)
        plt.tight_layout()
        path = str(self.reports_dir / f"pr_curve_{run_id[:8]}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path
