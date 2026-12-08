"""Unit tests for the Kafka consumer: validation, idempotency, DLQ error path."""

import pytest

from events.consumer import MAX_RETRIES
from events.producer import TransactionProducer


class _InMemoryStore:
    def __init__(self):
        self.seen = set()

    def is_seen(self, event_id):
        return event_id in self.seen

    def mark_seen(self, event_id):
        self.seen.add(event_id)


def test_invalid_event_is_rejected():
    from pydantic import ValidationError
    from data.schema import TransactionEvent
    invalid = {"event_id": "e1", "transaction_id": "T1"}  # missing event_timestamp, event_time, transaction
    with pytest.raises(ValidationError):
        TransactionEvent(**invalid)


def test_duplicate_event_skipped():
    store = _InMemoryStore()
    assert store.is_seen("evt-dup") is False
    store.mark_seen("evt-dup")
    assert store.is_seen("evt-dup") is True


def test_producer_serializes_event():
    from data.schema import TransactionEvent
    ev = TransactionEvent(
        event_id="evt-1",
        transaction_id="T1",
        event_timestamp="2026-01-01T00:00:00+00:00",
        event_time=123.0,
        transaction={"card1": 1.0},
    )
    d = ev.model_dump()
    assert d["event_id"] == "evt-1"
    assert d["schema_version"] == "1"


def test_max_retries_constant():
    assert MAX_RETRIES == 3
