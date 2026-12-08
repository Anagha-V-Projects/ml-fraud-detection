"""Publish sample IEEE-CIS transactions as versioned Kafka events.

Reads a sample of transactions (with identity left-joined) and publishes them to
the configured Kafka transaction topic. Intended for demo / integration testing
of the event-driven path. Degrades with a clear error if Kafka is unavailable.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

# Allow running as `python scripts/publish_events.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common.config import get_env
from common.logging import configure_logging, get_logger
from data.loader import load_raw, merge_identity, separate_features_target
from events.producer import TransactionProducer

logger = get_logger(__name__)


def main() -> None:
    configure_logging(level=get_env("LOG_LEVEL", "INFO"))
    bootstrap = get_env("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    topic = get_env("KAFKA_TRANSACTION_TOPIC", "transactions.v1")
    data_dir = get_env("DATA_DIR", "./data/raw")
    limit = int(get_env("PUBLISH_LIMIT", "50"))

    ds = load_raw(data_dir)
    test = merge_identity(ds.test_transaction, ds.test_identity)
    sample = test.head(limit)

    exclude = ["TransactionID", "TransactionDT", "isFraud"]
    feature_cols = [c for c in sample.columns if c not in exclude]

    producer = TransactionProducer(bootstrap_servers=bootstrap, topic=topic)

    published = 0
    for _, row in sample.iterrows():
        transaction = {c: (None if pd.isna(v) else v) for c, v in row[feature_cols].items()}
        transaction["TransactionID"] = str(row.get("TransactionID", ""))
        try:
            producer.send(
                event_id=f"evt-{row.get('TransactionID', '')}-{published}",
                transaction_id=str(row.get("TransactionID", "")),
                event_time=float(row.get("TransactionDT", 0.0) or 0.0),
                transaction=transaction,
            )
            published += 1
        except Exception as exc:  # noqa: BLE001
            logger.error("publish_failed", extra={"transaction_id": row.get("TransactionID"), "reason": str(exc)})

    producer.close()
    logger.info("publish_complete", extra={"published": published, "topic": topic})


if __name__ == "__main__":
    main()
