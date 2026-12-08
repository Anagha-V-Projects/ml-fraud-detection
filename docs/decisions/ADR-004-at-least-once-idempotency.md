# ADR-004: At-least-once Kafka delivery with event_id idempotency (not exactly-once)

**Status:** Accepted (implemented)
**Date:** 2026-12-06
**Author:** ML Engineer

## Context
Kafka provides at-least-once delivery by default. Claiming exactly-once end-to-end across Kafka + inference + storage would require distributed transactions / idempotent sinks that are not in place.

## Decision
Document at-least-once delivery. Make processing idempotent by `event_id` (Redis `SETNX` when available, in-memory set otherwise). A duplicate `event_id` is skipped rather than re-scored. Poison-pill messages are retried up to `MAX_RETRIES` (3) then dead-lettered to `transactions.dlq.v1`.

## Consequences
- **Positive:** Honest delivery semantics; duplicates are safe; no false claim of exactly-once.
- **Negative:** A consumer crash after scoring but before offset commit can cause a re-score (mitigated by idempotency on event_id).

## Alternatives considered
- Exactly-once via Kafka transactions + idempotent consumer: rejected — complexity not justified for a prototype; would need idempotent storage sink.
- At-most-once: rejected — would lose events on failure, unacceptable for audit.
