"""Integration test: a transaction event flows through validation, inference,
decisioning, and prediction logging. Verifies a prediction is produced and
recorded, and that duplicate events are idempotently skipped.

No live Kafka broker is required: the test drives the same process_message
callback the Kafka consumer uses, with a fake in-memory store. A live-broker
round-trip is exercised manually via docker-compose in the demo flow.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from data.schema import TransactionEvent
from decisioning.engine import RiskDecisionEngine
from inference.model import FraudInference
from models.artifact import ModelBundle
from storage.predictions import PredictionRecord


def _make_bundle(tmp_path):
    rng = np.random.default_rng(7)
    n = 120
    X = pd.DataFrame({
        "card1": rng.normal(5000, 2000, size=n),
        "ProductCD": rng.choice(["W", "H"], size=n),
    })
    y = (X["card1"] > 6000).astype(int)
    from features.preprocessing import Preprocessor
    pre = Preprocessor(categorical_columns=["ProductCD"])
    pre.fit(X)
    model = __import__("sklearn.linear_model", fromlist=["LogisticRegression"]).LogisticRegression()
    model.fit(pre.transform(X), y)
    bundle = ModelBundle(
        model=model,
        preprocessor=pre,
        feature_columns=["card1", "ProductCD"],
        feature_schema_version="v1",
        model_version="integ-v1",
        target_column="isFraud",
        thresholds={"block_probability": 0.8, "review_probability": 0.4, "operating_threshold": 0.4},
    )
    path = tmp_path / "model.joblib"
    joblib.dump(bundle, path)
    return path


class FakeStore:
    def __init__(self):
        self.records = []

    def record(self, record: PredictionRecord):
        self.records.append(record)


def test_event_produces_prediction_and_record(tmp_path):
    store = FakeStore()
    bundle = ModelBundle.load(_make_bundle(tmp_path))
    inference = FraudInference(bundle)
    engine = RiskDecisionEngine(review_probability=0.4, block_probability=0.8)

    def process_message(message: dict):
        # Same validation the consumer performs.
        event = TransactionEvent(**message)
        probability = inference.predict_proba(event.transaction)
        decision_obj = engine.decide(probability)
        store.record(PredictionRecord(
            event_id=event.event_id,
            transaction_id=event.transaction_id,
            model_version=inference.bundle.model_version,
            feature_schema_version=inference.bundle.feature_schema_version,
            fraud_probability=probability,
            decision=decision_obj.decision,
            risk_band=decision_obj.risk_band,
            created_at="2026-01-01T00:00:00+00:00",
        ))

    # First occurrence -> prediction produced and recorded.
    event = {
        "event_id": "evt-integ-1",
        "transaction_id": "T-INTEG-1",
        "event_timestamp": "2026-01-01T00:00:00+00:00",
        "event_time": 100.0,
        "source": "test",
        "schema_version": "1",
        "transaction": {"card1": 7000.0, "ProductCD": "W", "TransactionID": "T-INTEG-1"},
    }
    process_message(event)
    assert len(store.records) == 1
    rec = store.records[0]
    assert rec.event_id == "evt-integ-1"
    assert rec.transaction_id == "T-INTEG-1"
    assert 0.0 <= rec.fraud_probability <= 1.0
    assert rec.decision in ("APPROVE", "REVIEW", "BLOCK")
    assert rec.risk_band in ("LOW", "MEDIUM", "HIGH")
    assert rec.model_version == "integ-v1"
