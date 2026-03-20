"""
Pydantic Schemas for FastAPI Request/Response Validation
"""
from pydantic import BaseModel, Field, field_validator
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum


class RiskTier(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    MINIMAL = "MINIMAL"


class TransactionRequest(BaseModel):
    """Incoming transaction for real-time scoring."""
    transaction_id: Optional[str] = Field(None, description="Unique transaction identifier")
    user_id: str = Field(..., description="User/customer identifier", examples=["USR_ABC123"])
    amount: float = Field(..., gt=0, description="Transaction amount in local currency", examples=[245.50])
    merchant_category: str = Field(..., description="Merchant category code", examples=["grocery"])
    country: str = Field("KE", description="ISO 3166-1 alpha-2 country code", examples=["KE"])
    is_online: bool = Field(False, description="Whether this is an online/card-not-present transaction")
    is_international: bool = Field(False, description="Whether the merchant is international")
    device_fingerprint: Optional[str] = Field(None, description="Device fingerprint hash")
    ip_address: Optional[str] = Field(None, description="Client IP address")
    timestamp: Optional[str] = Field(None, description="ISO 8601 transaction time (defaults to now)")

    @field_validator("amount")
    @classmethod
    def amount_must_be_positive(cls, v):
        if v <= 0:
            raise ValueError("amount must be positive")
        return round(v, 2)

    @field_validator("country")
    @classmethod
    def country_uppercase(cls, v):
        return v.upper()

    model_config = {
        "json_schema_extra": {
            "example": {
                "transaction_id": "TXN_DEMO001",
                "user_id": "USR_KILONZO01",
                "amount": 15000.00,
                "merchant_category": "wire_transfer",
                "country": "CN",
                "is_online": True,
                "is_international": True,
                "device_fingerprint": "DEV_NEWDEVICE999",
            }
        }
    }


class PredictionResponse(BaseModel):
    """Fraud score result for a single transaction."""
    transaction_id: str
    fraud_probability: float = Field(..., ge=0, le=1)
    is_fraud: bool
    risk_tier: RiskTier
    risk_emoji: str
    threshold: float
    latency_ms: float
    model_version: str
    scored_at: str
    cached: bool
    alert_message: Optional[str] = None


class BatchTransactionRequest(BaseModel):
    """Batch scoring request."""
    transactions: List[TransactionRequest] = Field(..., min_length=1, max_length=500)


class BatchPredictionResponse(BaseModel):
    """Batch scoring results."""
    total: int
    fraud_count: int
    fraud_rate: float
    avg_latency_ms: float
    results: List[PredictionResponse]


class ModelInfoResponse(BaseModel):
    """Model health and metadata."""
    loaded: bool
    algorithm: str
    trained_at: str
    threshold: float
    feature_count: int
    metrics: Dict[str, Any]


class AlertEvent(BaseModel):
    """Fraud alert triggered by high-risk prediction."""
    alert_id: str
    transaction_id: str
    user_id: str
    fraud_probability: float
    risk_tier: str
    amount: float
    merchant_category: str
    country: str
    triggered_at: str
    is_acknowledged: bool = False
    notes: Optional[str] = None


class DriftReportResponse(BaseModel):
    """Evidently AI drift detection result."""
    report_generated_at: str
    n_features_analyzed: int
    drift_detected: bool
    drifted_features: List[str]
    dataset_drift_share: float
    details: Dict[str, Any]


class MetricsResponse(BaseModel):
    """Live system performance metrics."""
    total_predictions: int
    fraud_detected: int
    fraud_rate: float
    avg_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    uptime_seconds: float
    model_version: str


class HealthResponse(BaseModel):
    """Service health check."""
    status: str
    timestamp: str
    model_loaded: bool
    redis_connected: bool
    version: str
