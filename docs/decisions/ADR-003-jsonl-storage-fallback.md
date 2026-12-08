# ADR-003: PostgreSQL primary with JSONL file fallback for prediction logging

**Status:** Accepted (implemented)
**Date:** 2026-12-06
**Author:** ML Engineer

## Context
Durable audit records are required, but provisioning PostgreSQL locally adds setup friction. Redis must not be used as the durable event/log store per project boundaries.

## Decision
`PredictionStore` writes to PostgreSQL when available, falling back to an append-only JSONL file (`data/predictions.jsonl`) otherwise. Recorded fields are metadata only (event_id, transaction_id, model_version, probability, decision, risk_band, created_at) — never the full raw payload or card numbers.

## Consequences
- **Positive:** Prototype runs without a database; audit trail always preserved; graceful degradation.
- **Negative:** JSONL is not queryable like SQL; no concurrent write guarantees beyond single-process appends.

## Alternatives considered
- Redis as durable log: rejected — Redis is a cache/store, not an audit log; excluded by boundaries.
- Require PostgreSQL always: rejected — adds local setup friction for a demo.
