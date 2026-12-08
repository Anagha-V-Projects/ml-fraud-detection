"""FastAPI inference service for fraud scoring."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from common.config import load_config, get_env
from common.logging import configure_logging, CorrelationId, get_logger
from decisioning.engine import RiskDecisionEngine
from inference.model import FraudInference
from storage.predictions import PredictionStore, PredictionRecord

logger = get_logger(__name__)

INFERENCE: FraudInference | None = None
DECISION_ENGINE: RiskDecisionEngine | None = None
STORE: PredictionStore | None = None
CONFIG = None
MODEL_LOADED = False


class PredictRequest(BaseModel):
    event_id: str | None = Field(default=None)
    transaction: dict[str, Any] = Field(...)


class PredictResponse(BaseModel):
    request_id: str
    event_id: str | None
    transaction_id: str | None
    fraud_probability: float
    risk_band: str
    decision: str
    model_version: str
    feature_schema_version: str


class HealthResponse(BaseModel):
    status: str


class ReadyResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None = None
    feature_schema_version: str | None = None


def _load_model_bundle() -> tuple[FraudInference, RiskDecisionEngine, PredictionStore]:
    global CONFIG
    CONFIG = load_config()
    model_dir = get_env("MODEL_DIR", "./models/artifacts")
    model_version = get_env("MODEL_VERSION", "v1")
    artifact_path = None
    for candidate in (
        Path(model_dir) / f"model_{model_version}.joblib",
        Path(model_dir) / "model.joblib",
        Path(model_dir) / "model_bundle.joblib",
    ):
        if candidate.exists():
            artifact_path = candidate
            break
    if artifact_path is None:
        raise FileNotFoundError(
            f"No model artifact found in {model_dir}. Run `python scripts/train.py` first."
        )
    inference = FraudInference.from_artifact(artifact_path)
    engine = RiskDecisionEngine(
        review_probability=CONFIG.review_probability,
        block_probability=CONFIG.block_probability,
    )
    store = PredictionStore(enabled=True)
    return inference, engine, store


@asynccontextmanager
async def lifespan(app: FastAPI):
    global INFERENCE, DECISION_ENGINE, STORE, MODEL_LOADED
    configure_logging(level=get_env("LOG_LEVEL", "INFO"))
    try:
        INFERENCE, DECISION_ENGINE, STORE = _load_model_bundle()
        MODEL_LOADED = True
        logger.info("api_started", extra={"model_loaded": True})
    except Exception as exc:
        MODEL_LOADED = False
        logger.error("model_load_failed", extra={"reason": str(exc)})
    yield
    INFERENCE = None
    DECISION_ENGINE = None
    STORE = None
    MODEL_LOADED = False


app = FastAPI(title="Fraud Detection Prototype", version="0.1.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok")


@app.get("/ready", response_model=ReadyResponse)
def ready():
    return ReadyResponse(
        status="ready" if MODEL_LOADED else "not_ready",
        model_loaded=MODEL_LOADED,
        model_version=CONFIG.model_version if CONFIG else None,
        feature_schema_version=CONFIG.feature_schema_version if CONFIG else None,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request):
    if INFERENCE is None or DECISION_ENGINE is None or STORE is None:
        raise HTTPException(status_code=503, detail="Model not loaded; service not ready")

    request_id = req.event_id or str(uuid4())
    correlation_id = getattr(request.state, "correlation_id", None) or request_id
    with CorrelationId(correlation_id):
        transaction = req.transaction
        transaction_id = str(transaction.get("TransactionID", "unknown"))

        try:
            probability = INFERENCE.predict_proba(transaction)
        except Exception as exc:  # noqa: BLE001
            logger.error("inference_failed", extra={"event_id": request_id, "reason": str(exc)})
            raise HTTPException(status_code=422, detail=f"Inference failed: {exc}")

        decision_obj = DECISION_ENGINE.decide(probability)

        record = PredictionRecord(
            event_id=request_id,
            transaction_id=transaction_id,
            model_version=INFERENCE.bundle.model_version,
            feature_schema_version=INFERENCE.bundle.feature_schema_version,
            fraud_probability=probability,
            decision=decision_obj.decision,
            risk_band=decision_obj.risk_band,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        try:
            STORE.record(record)
        except Exception as exc:  # noqa: BLE001
            logger.warning("prediction_log_failed", extra={"event_id": request_id, "reason": str(exc)})

        logger.info(
            "prediction_served",
            extra={
                "event_id": request_id,
                "transaction_id": transaction_id,
                "probability": probability,
                "decision": decision_obj.decision,
                "risk_band": decision_obj.risk_band,
            },
        )

        return PredictResponse(
            request_id=request_id,
            event_id=req.event_id,
            transaction_id=transaction_id,
            fraud_probability=probability,
            risk_band=decision_obj.risk_band,
            decision=decision_obj.decision,
            model_version=INFERENCE.bundle.model_version,
            feature_schema_version=INFERENCE.bundle.feature_schema_version,
        )


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    logger.error("unhandled_error", extra={"reason": str(exc)})
    return JSONResponse(status_code=500, content={"detail": "internal server error"})
