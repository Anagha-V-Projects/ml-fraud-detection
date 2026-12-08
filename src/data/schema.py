"""Transaction event schema and dataset schema constants."""

from __future__ import annotations

from pydantic import BaseModel, Field, validator


class TransactionEvent(BaseModel):
    event_id: str = Field(...)
    transaction_id: str = Field(...)
    event_timestamp: str = Field(...)
    event_time: float = Field(...)
    source: str = Field(default="ieee-cis.proto")
    schema_version: str = Field(default="1")
    transaction: dict = Field(...)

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

LEAKAGE_COLUMNS = ["TransactionID"]
EXCLUDED_COLUMNS = ["TransactionID", "TransactionDT"]
