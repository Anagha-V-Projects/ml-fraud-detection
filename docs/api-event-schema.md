# API & Event Schema Documentation

**Status:** Implemented (prototype).
**Disclaimer:** Prototype schema — not a real payment network interface. No actual card numbers or customer data.

---

## 1. Transaction event schema (version 1)

Published to Kafka topic `transactions.v1` by `src/events/producer.py` and consumed by `src/events/consumer.py`.

```json
{
  "event_id": "evt-abc123",
  "transaction_id": "T-987654",
  "event_timestamp": "2026-12-06T12:34:56+00:00",
  "event_time": 12345.0,
  "source": "ieee-cis.proto",
  "schema_version": "1",
  "transaction": {
    "TransactionDT": 12345.0,
    "ProductCD": "W",
    "card1": 7000.0,
    "card2": 12.0,
    "addr1": 300.0,
    "P_emaildomain": "gmail.com",
    "DeviceType": "desktop",
    "TransactionID": "T-987654"
    // ... any model-required raw feature columns
  }
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `event_id` | string | Yes | Unique idempotency key |
| `transaction_id` | string | Yes | Proxy transaction identifier |
| `event_timestamp` | string (ISO-8601) | Yes | Processing time when produced |
| `event_time` | number | Yes | Dataset-relative event time (`TransactionDT`) |
| `source` | string | No | Domain/source metadata (default `ieee-cis.proto`) |
| `schema_version` | string | No | Event schema version (default `1`) |
| `transaction` | object | Yes | Model-required transaction attributes (raw feature names) |

### Validation rules
- `event_id` and `transaction_id` must be non-empty.
- `transaction` must contain the model feature columns; missing columns become NaN and are imputed at transform time.
- Invalid messages are retried up to `MAX_RETRIES` (3) then dead-lettered to `transactions.dlq.v1`.

### Idempotency
Processing is keyed on `event_id`. A duplicate `event_id` is skipped (not re-scored). Redis `SETNX` is used when available; an in-memory set is the fallback.

### Delivery semantics
At-least-once from Kafka. **Exactly-once end-to-end is not claimed.** Duplicate processing is made safe by idempotency on `event_id`.

---

## 2. Inference API

### `POST /predict`
**Request:**
```json
{
  "event_id": "evt-demo-1",
  "transaction": {
    "card1": 7000,
    "ProductCD": "W",
    "TransactionID": "T-DEMO-1"
  }
}
```
| Field | Type | Required | Description |
|---|---|---|---|
| `event_id` | string | No | Optional idempotency/request id (generated if omitted) |
| `transaction` | object | Yes | Transaction attributes (raw feature column names) |

**Response (200):**
```json
{
  "request_id": "evt-demo-1",
  "event_id": "evt-demo-1",
  "transaction_id": "T-DEMO-1",
  "fraud_probability": 0.72,
  "risk_band": "MEDIUM",
  "decision": "REVIEW",
  "model_version": "v1",
  "feature_schema_version": "v1"
}
```

| Field | Description |
|---|---|
| `request_id` | Echo of `event_id` or a generated UUID |
| `event_id` | Echo of input `event_id` (null if omitted) |
| `transaction_id` | Extracted from `transaction.TransactionID` |
| `fraud_probability` | Model score in [0, 1] |
| `risk_band` | `LOW` / `MEDIUM` / `HIGH` |
| `decision` | `APPROVE` / `REVIEW` / `BLOCK` |
| `model_version` | Version of the loaded model artifact |
| `feature_schema_version` | Version of the feature schema |

**Errors:**
- `503` — model not loaded (service not ready)
- `422` — validation or inference failure
- `500` — unhandled server error

### `GET /health` (liveness)
Response: `{"status": "ok"}`. Indicates the service process is up.

### `GET /ready` (readiness)
Response:
```json
{
  "status": "ready",
  "model_loaded": true,
  "model_version": "v1",
  "feature_schema_version": "v1"
}
```
`status` is `not_ready` and `model_loaded` is `false` when the model artifact is missing.

---

## 3. Decision thresholds

Configured in `configs/thresholds.yaml`:
- `block_probability` (default 0.80): `p >= block` → BLOCK
- `review_probability` (default 0.40): `review <= p < block` → REVIEW
- otherwise → APPROVE

These are prototype decision labels, not real authorization actions. Thresholds are chosen from validation analysis against a review-capacity / false-positive constraint — never simply 0.5.

---

## 4. Versioning

- Model version: `MODEL_VERSION` env var (default `v1`); artifact path `models/artifacts/model_<version>.joblib`.
- Feature schema version: `feature_schema_version` in `configs/model.yaml` (default `v1`).
- Event schema version: `schema_version` field in the event (default `1`).
