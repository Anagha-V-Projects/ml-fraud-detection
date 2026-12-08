"""Unit tests for the prediction/audit store (JSONL fallback path)."""

import json
import os
import tempfile
from pathlib import Path

from storage.predictions import PredictionStore, PredictionRecord, FALLBACK_FILE


def test_record_writes_jsonl_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr("storage.predictions.FALLBACK_FILE", tmp_path / "predictions.jsonl")
    store = PredictionStore(enabled=True)
    # Force fallback (no PG).
    store.pg = None

    record = PredictionRecord(
        event_id="evt-1",
        transaction_id="T1",
        model_version="v1",
        feature_schema_version="v1",
        fraud_probability=0.75,
        decision="REVIEW",
        risk_band="MEDIUM",
        created_at="2026-01-01T00:00:00+00:00",
    )
    store.record(record)

    lines = (tmp_path / "predictions.jsonl").read_text().strip().splitlines()
    assert len(lines) == 1
    obj = json.loads(lines[0])
    assert obj["event_id"] == "evt-1"
    assert obj["decision"] == "REVIEW"
    assert obj["pg_available"] is False


def test_disabled_store_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr("storage.predictions.FALLBACK_FILE", tmp_path / "predictions.jsonl")
    store = PredictionStore(enabled=False)
    record = PredictionRecord(
        event_id="evt-2", transaction_id="T2", model_version="v1",
        feature_schema_version="v1", fraud_probability=0.1, decision="APPROVE",
        risk_band="LOW", created_at="2026-01-01T00:00:00+00:00",
    )
    store.record(record)
    assert not (tmp_path / "predictions.jsonl").exists()
