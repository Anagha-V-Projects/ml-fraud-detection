"""Versioned transaction event schema and IEEE-CIS dataset schema constants.

This module defines two things:

1. The `TransactionEvent` Pydantic model — the structure of a transaction event
   published to Kafka. It includes an `event_id` for idempotency (so the same
   transaction isn't processed twice) and a nested `transaction` dict holding
   the model's input features.

2. Constants documenting the IEEE-CIS dataset schema (which columns are the
   target, time column, identifiers, etc.).

Important: This is a PROTOTYPE schema. It does not contain real customer IDs,
card numbers, merchant names, or payment authorization outcomes.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, validator


class TransactionEvent(BaseModel):
    """A single versioned transaction event published to Kafka.

    Fields:
    - event_id: Unique idempotency key. If the same event_id arrives twice,
      the second one is skipped.
    - transaction_id: Proxy identifier for the transaction.
    - event_timestamp: ISO-8601 timestamp of when the event was produced.
    - event_time: Dataset-relative time (TransactionDT), NOT a real timestamp.
    - source: Domain/source metadata (defaults to "ieee-cis.proto").
    - schema_version: Version of this event schema (defaults to "1").
    - transaction: The raw transaction attributes required by the model.
    """

    event_id: str = Field(..., description="Unique idempotency key for the event")
    transaction_id: str = Field(..., description="Proxy transaction identifier")
    event_timestamp: str = Field(..., description="ISO-8601 processing time when produced")
    event_time: float = Field(..., description="Dataset-relative event time (TransactionDT)")
    source: str = Field(default="ieee-cis.proto", description="Domain/source metadata")
    schema_version: str = Field(default="1", description="Event schema version")
    transaction: dict = Field(..., description="Model-required transaction attributes")

    @validator("event_id")
    def _non_empty_event_id(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("event_id must not be empty")
        return v.strip()

    @validator("transaction_id")
    def _non_empty_transaction_id(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("transaction_id must not be empty")
        return v.strip()


# IEEE-CIS dataset schema documentation.
# Source: IEEE-CIS Fraud Detection (Kaggle competition), joined on TransactionID.
# License: see Kaggle competition terms; this prototype redistributes nothing.
DATASET_SCHEMA = {
    "source": "IEEE-CIS Fraud Detection (Kaggle)",
    "tables": ["train_transaction", "train_identity", "test_transaction", "test_identity"],
    "join_key": "TransactionID",
    "target": "isFraud",
    "time_column": "TransactionDT",
    "note": (
        "TransactionDT is a timedelta from a reference datetime, not a real timestamp. "
        "Not all transactions have a matching identity record (left join)."
    ),
}

# Leakage-prone identifiers that must NOT be used as model features.
LEAKAGE_COLUMNS = ["TransactionID"]

# Columns that are never fed into the model in this baseline.
EXCLUDED_COLUMNS = ["TransactionID", "TransactionDT"]
