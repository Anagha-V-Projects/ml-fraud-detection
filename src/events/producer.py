"""Kafka producer for versioned transaction events."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import json
from kafka import KafkaProducer

from common.logging import get_logger
from data.schema import TransactionEvent

logger = get_logger(__name__)


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, default=str, ensure_ascii=False)


class TransactionProducer:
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
        self.producer.flush()
        self.producer.close()
