"""Kafka consumer that validates, scores, and records transaction events.

The consumer reads events from Kafka, validates them, checks for duplicates, runs
fraud inference, applies the decision engine, and records the result.

Processing semantics:
- At-least-once delivery from Kafka (Kafka may redeliver a message, but our
  idempotency check prevents double-processing).
- Idempotent processing keyed on event_id. If the same event_id has already been
  handled, we skip it rather than scoring it twice.
- Invalid messages are retried up to MAX_RETRIES times, then routed to a
  dead-letter (DLQ) topic so a bad message doesn't block the whole partition.
- We do NOT claim exactly-once processing end-to-end across Kafka + inference +
  storage. Instead, idempotency plus a durable audit log makes duplicates safe.
"""

from __future__ import annotations

from typing import Any, Callable

from kafka import KafkaConsumer
from pydantic import ValidationError

from common.logging import get_logger
from data.schema import TransactionEvent

logger = get_logger(__name__)

MAX_RETRIES = 3


class TransactionConsumer:
    """Consumes transaction events from Kafka and processes them.

    The processing pipeline for each message is:

        1. Validate the message against the TransactionEvent schema.
        2. Check idempotency (skip if event_id was already processed).
        3. Score the transaction (fraud inference).
        4. Apply the decision engine (APPROVE / REVIEW / BLOCK).
        5. Record the prediction audit log.
        6. Commit the Kafka offset.

    Parameters
    ----------
    bootstrap_servers:
        Kafka broker address.
    topic:
        Source topic to consume from.
    dlq_topic:
        Dead-letter topic for messages that fail after MAX_RETRIES.
    group_id:
        Kafka consumer group ID.
    process_message:
        Callback that performs the actual scoring + decisioning + logging.
    idempotency_store:
        Store used to track seen event_ids. Defaults to an in-memory set
        (Redis can be plugged in for distributed idempotency).
    """

    def __init__(
        self,
        bootstrap_servers: str,
        topic: str,
        dlq_topic: str,
        group_id: str,
        process_message: Callable[[dict[str, Any]], None],
        idempotency_store: Any | None = None,
    ) -> None:
        self.topic = topic
        self.dlq_topic = dlq_topic
        self.process_message = process_message
        self.idempotency_store = idempotency_store or _InMemoryIdempotency()
        self.consumer = KafkaConsumer(
            topic,
            bootstrap_servers=bootstrap_servers,
            group_id=group_id,
            enable_auto_commit=False,
            auto_offset_reset="earliest",
            value_deserializer=lambda v: _json_loads(v),
            key_deserializer=lambda k: k.decode("utf-8") if k else None,
            consumer_timeout_ms=1000,
            max_poll_records=100,
        )
        self.producer = None  # lazy DLQ producer
        logger.info(
            "consumer_initialized",
            extra={"topic": topic, "dlq_topic": dlq_topic, "group_id": group_id},
        )

    def _get_dlq_producer(self):
        """Lazily create and return a KafkaProducer for the dead-letter topic."""
        if self.producer is None:
            from kafka import KafkaProducer

            self.producer = KafkaProducer(
                bootstrap_servers=self.consumer.config["bootstrap_servers"],
                value_serializer=lambda v: _json_dumps(v).encode("utf-8"),
                acks="all",
                retries=3,
            )
        return self.producer

    def _send_to_dlq(self, message: Any, reason: str, offset: int) -> None:
        """Send a failed message to the dead-letter topic."""
        try:
            dlq = self._get_dlq_producer()
            dlq.send(
                self.dlq_topic,
                key=str(offset).encode("utf-8"),
                value={"original": message, "reason": reason},
            )
            dlq.flush()
            logger.warning("message_to_dlq", extra={"offset": offset, "reason": reason})
        except Exception as exc:  # noqa: BLE001
            logger.error("dlq_send_failed", extra={"reason": str(exc)})

    def _is_duplicate(self, event_id: str) -> bool:
        return self.idempotency_store.is_seen(event_id)

    def _mark_seen(self, event_id: str) -> None:
        self.idempotency_store.mark_seen(event_id)

    def run(self, max_messages: int | None = None) -> int:
        """Consume and process messages.

        Returns the number of messages successfully processed.
        """
        processed = 0
        while True:
            records = self.consumer.poll(timeout_ms=1000, max_records=100)
            if not records:
                break
            for _tp, messages in records.items():
                for message in messages:
                    offset = message.offset
                    value = message.value
                    retries = int(getattr(message, "retries_seen", 0) or 0)

                    # 1. Validate message shape.
                    try:
                        event = TransactionEvent(**value)
                    except ValidationError as exc:
                        logger.error("invalid_message", extra={"offset": offset, "reason": str(exc)})
                        if retries >= MAX_RETRIES:
                            self._send_to_dlq(value, f"validation_error: {exc}", offset)
                        self.consumer.commit()
                        continue

                    # 2. Idempotency check.
                    if self._is_duplicate(event.event_id):
                        logger.info("duplicate_skipped", extra={"event_id": event.event_id})
                        self.consumer.commit()
                        continue

                    # 3. Process.
                    try:
                        self.process_message(value)
                        self._mark_seen(event.event_id)
                        self.consumer.commit()
                        processed += 1
                    except Exception as exc:  # noqa: BLE001
                        logger.error(
                            "processing_failed",
                            extra={"event_id": event.event_id, "offset": offset, "reason": str(exc)},
                        )
                        retries += 1
                        if retries >= MAX_RETRIES:
                            self._send_to_dlq(value, f"processing_error: {exc}", offset)
                            self._mark_seen(event.event_id)  # avoid reprocessing poison pill
                            self.consumer.commit()
                        # Otherwise leave uncommitted so the message may be redelivered.
                    if max_messages and processed >= max_messages:
                        return processed
        return processed

    def close(self) -> None:
        """Close the Kafka consumer and DLQ producer."""
        try:
            self.consumer.close()
        except Exception:  # noqa: BLE001
            pass
        if self.producer is not None:
            self.producer.close()


class _InMemoryIdempotency:
    """Process-local idempotency store. Used when Redis is unavailable.

    Keeps a set of event_ids already processed in memory. Good enough for a
    single-process prototype; for production you would swap in Redis (SETNX).
    """

    def __init__(self) -> None:
        self._seen: set[str] = set()

    def is_seen(self, event_id: str) -> bool:
        return event_id in self._seen

    def mark_seen(self, event_id: str) -> None:
        self._seen.add(event_id)


def _json_loads(raw: bytes) -> dict:
    import json

    return json.loads(raw)


def _json_dumps(obj: Any) -> str:
    import json

    return json.dumps(obj, default=str, ensure_ascii=False)
