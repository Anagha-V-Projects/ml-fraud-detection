# System Design Document — Fraud Detection & Risk Scoring Platform

**Status:** Prototype (implemented) with design-only extensions noted.
**Audience:** ML engineering, backend/system architecture, interview review.
**Disclaimer:** This is a portfolio prototype, not a production payment authorization system. It does not integrate with real payment networks and does not prevent real-world fraud.

---

## 1. Overview

The platform accepts transaction events, validates and normalizes them, generates the features required by a fraud model, runs inference, converts the probability into an actionable risk decision (`APPROVE` / `REVIEW` / `BLOCK`), and records predictions with metadata. It exposes a FastAPI inference API plus health/readiness endpoints, and an event-driven Kafka path for asynchronous processing.

The design favors a **small, modular monolith** over unnecessary microservices: one codebase, clear package boundaries (`src/{data,features,models,inference,decisioning,events,storage,api,common}`), and configuration kept out of source code (YAML + environment variables).
---

## 2. Component catalog

### 2.1 API layer (`src/api/`)
**Purpose:** Serve real-time fraud scoring over HTTP.
**Endpoints:**
- `POST /predict` — validate input (Pydantic), apply the exact training-time feature transformation, load the saved model artifact, return fraud probability + risk band + decision + model version + request id, and log the prediction.
- `GET /health` — liveness: service process is up.
- `GET /ready` — readiness: model artifact + preprocessor are loadable (separate from liveness).
**Technology:** FastAPI + Pydantic + Uvicorn.
**Why:** FastAPI gives automatic OpenAPI docs, Pydantic-based validation, and high async performance with minimal boilerplate — appropriate for a prototype inference service.
**Alternatives considered:** Flask (less built-in validation), Starlette directly (more boilerplate), gRPC (overkill, less browser/tooling friendly).
**Failure scenarios:** Model artifact missing → service starts but `/ready` returns `not_ready`, `/predict` returns 503. Inference errors → 422. Unhandled errors → 500 with structured log.
**Security:** Full request payload is never logged; only metadata (event id, transaction id, probability, decision) is logged. Secrets via env vars only.

### 2.2 Data layer (`src/data/`)
**Purpose:** Load IEEE-CIS train/test tables, left-join identity (incomplete coverage), validate schema, perform chronological split on `TransactionDT`, separate features/target, compute class balance.
**Technology:** pandas.
**Why:** pandas is the standard for tabular ML preprocessing at this scale (~600k rows); Polars was considered but pandas matches the existing sklearn stack and is already installed.
**Leakage controls:** `TransactionID` and `TransactionDT` are excluded from features; `TransactionDT` drives the chronological split only; identity is left-joined without inventing histories.

### 2.3 Feature engineering (`src/features/`)
**Purpose:** A scikit-learn `ColumnTransformer` fitted **only on the training partition**, persisted with the model artifact.
- Numeric: median imputation (fit on train).
- Categorical: cast to string (missing → `__missing__` token), then one-hot encoding with `handle_unknown='ignore'` and `min_frequency=20` (sparse output).
**Why:** Guarantees inference applies the exact training-time transformation (no refitting, no future leakage). `handle_unknown='ignore'` means unseen categories at inference don't break the pipeline.
**Alternatives considered:** Target encoding (rejected — leakage risk with temporal splits), a feature-store framework (rejected — out of scope per boundaries; design-only).
**Failure:** Unfitted preprocessor raises a clear `RuntimeError` at transform time.

### 2.4 Models (`src/models/`)
**Purpose:** Train baseline Logistic Regression and tree-based LightGBM; bundle the fitted estimator, fitted preprocessor, feature columns, schema version, model version, and thresholds into a single versioned `ModelBundle` persisted with joblib.
**Metrics:** PR-AUC (primary, for imbalance), ROC-AUC, precision, recall, F1, FPR, confusion matrix. Accuracy is deliberately not reported as a headline metric.
**Technology:** scikit-learn + LightGBM + joblib.
**Why:** Bundling model + preprocessor + schema together guarantees inference-time consistency and version traceability.
**Alternatives considered:** XGBoost (similar to LightGBM; LightGBM chosen for speed/categorical handling), a model registry (MLflow) — design-only, not implemented.

### 2.5 Decision engine (`src/decisioning/`)
**Purpose:** Convert fraud probability into `APPROVE` / `REVIEW` / `BLOCK` using configurable thresholds.
- `p >= block` → BLOCK (HIGH band)
- `review <= p < block` → REVIEW (MEDIUM band)
- `p < review` → APPROVE (LOW band)
**Technology:** pure Python dataclass.
**Why:** Thresholds are explicit, configurable via `configs/thresholds.yaml`, and justified against a review-capacity / false-positive constraint — never simply 0.5.
**Failure:** Probabilities outside [0,1] raise `ValueError`; invalid threshold ordering (review > block) raises at construction.

### 2.6 Inference (`src/inference/`)
**Purpose:** Load a `ModelBundle`, align a raw transaction dict to the training feature columns (missing → NaN, imputed at transform), call `predict_proba`, clamp to [0,1].
**Why:** Keeps the model-loading and scoring logic separate from the HTTP layer so it can be reused by both the API and the Kafka consumer.

### 2.7 Event processing (`src/events/`)
**Purpose:** Publish and consume versioned transaction events over Kafka.
**Producer (`producer.py`):** Publishes `TransactionEvent` (Pydantic v1 schema: `event_id`, `transaction_id`, `event_timestamp`, `event_time`, `source`, `schema_version`, `transaction`) to the configured topic. Keyed by `event_id` for ordering. `acks='all'`, retries=3.
**Consumer (`consumer.py`):**
1. Validates each message against `TransactionEvent` (Pydantic).
2. Idempotency check keyed on `event_id` (Redis `SETNX` when Redis available, in-memory set otherwise).
3. Processes (score + decide + log).
4. Commits offset after success.
5. Invalid messages: retried up to `MAX_RETRIES` (3) then routed to dead-letter topic `transactions.dlq.v1`.
**Delivery semantics:** At-least-once from Kafka. **Exactly-once end-to-end is NOT claimed** across Kafka + inference + storage; idempotency on `event_id` makes duplicate processing safe (a duplicate is skipped rather than double-scored).
**Partition key:** `event_id` (or `transaction_id`) — keeps all events for a logical transaction on the same partition for ordering within a key.
**Why Kafka:** Decouples ingestion from scoring, provides buffering/replay, and demonstrates event-driven architecture relevant to the role.
**Alternatives considered:** Redis streams (simpler but less durable replay), direct HTTP (no buffering/replay). Kafka chosen to demonstrate event-driven processing.

### 2.8 Storage (`src/storage/`)
**Purpose:** Durable prediction/audit log.
**Backend:** PostgreSQL (primary) with an append-only JSONL file fallback (`data/predictions.jsonl`) when PostgreSQL is unavailable. The prototype keeps working without a database.
**What is recorded:** event_id, transaction_id, model_version, feature_schema_version, fraud_probability, decision, risk_band, created_at. **Not** the full raw transaction payload or card numbers.
**Why:** PostgreSQL is the natural durable store for audit records; the JSONL fallback makes the prototype runnable locally without provisioning a DB. Redis is explicitly **not** used as the durable log (it's for online features/velocity counters only, design-only in this prototype).
**Secrets:** DB credentials via environment variables only, never committed.

### 2.9 Common (`src/common/`)
**Purpose:** Shared config loading (YAML + env) and structured JSON logging with correlation IDs.
**Why:** Correlation IDs let you trace a request/event through API → inference → storage. JSON logs are ingestible by log collectors. Secrets never in source code.

---

## 3. Data flow

### 3.1 Synchronous inference (API)
```
Client → POST /predict → FastAPI → Pydantic validate → FraudInference.predict_proba
                                                  → (preprocessor.transform → model.predict_proba)
                                                  → RiskDecisionEngine.decide → APPROVE/REVIEW/BLOCK
                                                  → PredictionStore.record (metadata only)
                                                  → Response: probability, band, decision, model version
```

### 3.2 Event-driven (Kafka)
```
Producer publishes TransactionEvent → Kafka topic transactions.v1
Consumer polls → validate (Pydantic) → idempotency check (event_id)
  → score + decide → PredictionStore.record → commit offset
Invalid/poison-pill → DLQ (transactions.dlq.v1) after MAX_RETRIES
```

---

## 4. Technology choices & rationale

| Layer | Choice | Why appropriate | Alternative considered |
|---|---|---|---|
| Language | Python 3.11 | Team ML stack, rich ecosystem | — |
| Data processing | pandas | Tabular ML standard, already installed | Polars (considered; pandas sufficient) |
| ML | scikit-learn + LightGBM | Baseline + tree-based, strong fraud performance | XGBoost (similar; LightGBM faster) |
| API | FastAPI + Pydantic | Validation + OpenAPI + async, minimal boilerplate | Flask (less validation), gRPC (overkill) |
| Event bus | Apache Kafka | Durable replay, buffering, at-least-once | Redis Streams (simpler, less replay), HTTP (no buffering) |
| Cache/online features | Redis | Atomic counters, TTL, idempotency (design-only for velocity) | — (in-memory used in prototype) |
| Durable log | PostgreSQL + JSONL fallback | Audit-grade durability + local runnability | Redis (rejected as durable log per boundaries) |
| Serialization | joblib | Bundles sklearn estimators + preprocessors | pickle (joblib better for numpy arrays) |
| Config | YAML + env | Separation of config from code, secrets via env | hardcoded (rejected) |
| Logging | structured JSON + correlation IDs | Observable, traceable, ingestible | plain text (less machine-parseable) |
| Tests | pytest | Standard, fixtures, async support | — |

---

## 5. Failure scenarios & handling

| Failure | Handling |
|---|---|
| Model artifact missing at API startup | Service starts; `/ready` → `not_ready`; `/predict` → 503 |
| Inference error on a request | 422 with error detail; structured log |
| Invalid Kafka message | Retried up to 3×, then dead-letter topic |
| Duplicate event_id | Skipped (idempotent), no double-scoring |
| PostgreSQL unavailable | JSONL file fallback; prediction still recorded |
| Redis unavailable | In-memory idempotency store (process-local) |
| Unseen category at inference | `handle_unknown='ignore'` → all-zero one-hot for that column |
| Malformed JSON body | FastAPI/Pydantic → 422 |

---

## 6. Scaling strategy (design-level)

- **Inference API:** Stateless; scale horizontally behind a load balancer. Model bundle loaded once per worker at startup.
- **Kafka:** Increase partitions for consumer parallelism; ordering preserved per partition key.
- **PostgreSQL:** Read replicas for audit queries; connection pooling.
- **Redis (design-only):** Velocity counters with TTL; shard by `event_id`/`transaction_id` prefix.
- **Offline features (design-only):** PySpark for large-scale feature engineering on partitioned data.

Kubernetes, autoscaling, multi-region, and disaster recovery are **design-only** (not implemented) per project boundaries.

---

## 7. Security considerations

- No actual card numbers, customer IDs, or merchant names are used, stored, or logged.
- Full transaction payloads are not logged; only metadata + decision.
- Secrets (DB passwords) via environment variables; `.env` is gitignored.
- Input validation via Pydantic; payload size limits should be enforced at the ingress/load-balancer level in production.
- Model artifact and feature-schema versioning for auditability and rollback.

