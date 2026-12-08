"""API tests with FastAPI TestClient. Singletons are monkeypatched so no trained
artifact or Kafka/PostgreSQL is required.
"""

import pytest
from fastapi.testclient import TestClient

import api.app as app_module


class FakeInference:
    bundle = type("B", (), {
        "model_version": "test-v1",
        "feature_schema_version": "v1",
    })()
    feature_columns = ["card1"]

    def predict_proba(self, transaction):
        return float(transaction.get("card1", 0) / 10000.0)


class FakeDecision:
    decision = "REVIEW"
    risk_band = "MEDIUM"
    probability = 0.5
    threshold_review = 0.4
    threshold_block = 0.8


class FakeDecisionEngine:
    def decide(self, probability):
        return FakeDecision()


class FakeStore:
    def __init__(self):
        self.records = []

    def record(self, record):
        self.records.append(record)


@pytest.fixture
def client(monkeypatch):
    store = FakeStore()
    monkeypatch.setattr(app_module, "INFERENCE", FakeInference())
    monkeypatch.setattr(app_module, "DECISION_ENGINE", FakeDecisionEngine())
    monkeypatch.setattr(app_module, "STORE", store)
    monkeypatch.setattr(app_module, "MODEL_LOADED", True)
    monkeypatch.setattr(app_module, "CONFIG", type("C", (), {
        "model_version": "test-v1",
        "feature_schema_version": "v1",
    })())
    return TestClient(app_module.app), store


def test_predict(client):
    test_client, store = client
    resp = test_client.post("/predict", json={"event_id": "evt-1", "transaction": {"card1": 5000, "TransactionID": "T1"}})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["decision"] == "REVIEW"
    assert body["risk_band"] == "MEDIUM"
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["model_version"] == "test-v1"
    assert body["request_id"] == "evt-1"
    assert len(store.records) == 1
    assert store.records[0].transaction_id == "T1"


def test_predict_missing_model_returns_503(monkeypatch):
    monkeypatch.setattr(app_module, "INFERENCE", None)
    monkeypatch.setattr(app_module, "DECISION_ENGINE", None)
    monkeypatch.setattr(app_module, "STORE", None)
    monkeypatch.setattr(app_module, "MODEL_LOADED", False)
    test_client = TestClient(app_module.app)
    resp = test_client.post("/predict", json={"transaction": {"card1": 1}})
    assert resp.status_code == 503


def test_health(client):
    test_client, _ = client
    resp = test_client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_ready(client):
    test_client, _ = client
    resp = test_client.get("/ready")
    assert resp.status_code == 200
    assert resp.json()["model_loaded"] is True
