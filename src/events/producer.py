"""Kafka producer for versioned transaction events.

Publishes TransactionEvent payloads to the configured Kafka topic. Each event is
keyed by event_id so that all events for the same logical transaction land on the
same partition (preserving order within a key).

Configuration:
- acks="all": wait for all in-sync replicas to acknowledge before considering a
  send successful (stronger durability).
- retries=3: automatically retry if a send fails due to a transient error.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from kafka import KafkaProducer

from common.logging import get_logger
from data.schema import TransactionEvent

logger = get_logger(__name__)


class TransactionProducer:
    """Publishes versioned transaction events to a Kafka topic.

    Parameters
    ----------
    bootstrap_servers:
        Kafka broker address (e.g. "localhost:9092").
    topic:
        Kafka topic to publish to (e.g. "transactions.v1").
    schema_version:
        Version string to embed in each event (defaults to "1").
    source:
        Source/domain metadata embedded in each event.
    """

    def __init__(
        self,
        bootstrap_servers: str,
        topic: str,
        schema_version: str = "1",
        source: str = "ieee-cis.proto",
    ) -> None:
        self.topic = topic
        self.schema_version = schema_version
        self.source = source
        self.producer = KafkaProducer(
            bootstrap_servers=bootstrap_servers,
            value_serializer=lambda v: json_dumps(v).encode("utf-8"),
            key_serializer=lambda k: k.encode("utf-8") if k else None,
            acks="all",
            retries=3,
            request_timeout_ms=30000,
        )
        logger.info(
            "producer_initialized",
            extra={"topic": topic, "bootstrap_servers": bootstrap_servers},
        )

    def send(self, event_id: str, transaction_id: str, event_time: float,
             transaction: dict[str, Any], key: str | None = None) -> Any:
        """Publish a single transaction event to Kafka.

        Parameters
        ----------
        event_id:
            Unique idempotency key for the event.
        transaction_id:
            Proxy transaction identifier.
        event_time:
            Dataset-relative event time (TransactionDT).
        transaction:
            Raw transaction attributes required by the model.
        key:
            Optional Kafka message key. Defaults to event_id if not provided.

        Returns
        -------
        The Kafka record metadata for the sent message.
        """
        event = TransactionEvent(
            event_id=event_id,
            transaction_id=transaction_id,
            event_timestamp=datetime.now(timezone.utc).isoformat(),
            event_time=float(event_time),
            source=self.source,
            schema_version=self.schema_version,
            transaction=transaction,
        )
        future = self.producer.send(self.topic, key=key or event_id, value=event.model_dump())
        self.producer.flush()
        record_metadata = future.get(timeout=30)
        logger.info(
            "event_published",
            extra={"event_id": event_id, "transaction_id": transaction_id, "topic": self.topic},
        )
        return record_metadata

    def close(self) -> None:
        """Flush and close the producer."""
        self.producer.flush()
        self.producer.close()


def json_dumps(obj: Any) -> str:
    import json

    return json.dumps(obj, default=str, ensure_ascii=False)
