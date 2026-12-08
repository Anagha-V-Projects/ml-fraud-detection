# Architecture — Fraud Detection & Risk Scoring Platform

**Status:** Implemented (prototype) with design-only extensions noted.
**Disclaimer:** Portfolio prototype — not a production payment authorization system.

---

## 1. Architecture diagram

```mermaid
flowchart TD
    subgraph Client["Client / Demo"]
        API_Caller[("API caller / curl")]
        Publisher[("Event publisher")]
    end

    subgraph API["FastAPI inference service (port 8000)"]
        Health[GET /health]
        Ready[GET /ready]
        Predict[POST /predict]
    end

    subgraph Core["Core ML / decisioning (in-process)"]
        Infer[FraudInference: preprocess + predict_proba]
        Decide[RiskDecisionEngine: APPROVE/REVIEW/BLOCK]
        Store[PredictionStore: PostgreSQL + JSONL fallback]
    end

    subgraph Events["Event-driven path (Kafka)"]
        Topic1[("Kafka: transactions.v1")]
        DLQ[("Kafka: transactions.dlq.v1")]
        Consumer[Kafka consumer: validate → idempotency → score → log → commit]
    end

    subgraph External["External infra (docker-compose)"]
        Kafka[(Apache Kafka)]
        Redis[(Redis: idempotency/velocity counters, design-only)]
        PG[(PostgreSQL: audit log)]
    end

    API_Caller --> Predict
    Publisher --> Topic1
    Predict --> Infer
    Infer --> Decide
    Decide --> Store
    Consumer --> Infer
    Consumer --> Decide
    Consumer --> Store
    Topic1 -.-> Consumer
    Consumer -.-> DLQ
    Store -. PG
    Infer -. Redis
```

### Diagram key
- **Solid arrows:** synchronous request/response (API path).
- **Dotted arrows:** asynchronous event flow (Kafka path).
- **Redis / PostgreSQL:** optional external infrastructure; the API falls back to JSONL storage and in-memory idempotency when they are unavailable.

---

## 2. Component responsibilities

| Component | Responsibility | Tech | Implemented? |
|---|---|---|---|
| FastAPI API | `/predict`, `/health`, `/ready`; input validation; prediction logging | FastAPI, Pydantic | ✅ |
| FraudInference | Load ModelBundle; exact training-time transform; `predict_proba` | scikit-learn, LightGBM, joblib | ✅ |
| RiskDecisionEngine | Configurable APPROVE/REVIEW/BLOCK thresholds | Python dataclass | ✅ |
| PredictionStore | Durable audit log (PostgreSQL primary, JSONL fallback) | psycopg2 / file | ✅ |
| Kafka producer | Publish versioned `TransactionEvent` to `transactions.v1` | kafka-python | ✅ |
| Kafka consumer | Validate, idempotency, retry/DLQ, score, decide, log, commit | kafka-python | ✅ |
| Preprocessing | Fit-on-train ColumnTransformer (median + sparse one-hot) | scikit-learn | ✅ |
| Training pipeline | Chronological split; LR + LightGBM; select by PR-AUC; persist bundle | scikit-learn, LightGBM | ✅ |
| Evaluation pipeline | Held-out test-set metrics (no training leakage) | scikit-learn | ✅ |

---

## 3. Deployment (local)

`docker-compose.yml` brings up ZooKeeper, Kafka, Redis, PostgreSQL, and the API container. The API container runs `scripts/train.py` on startup then serves `uvicorn`. The API degrades gracefully (JSONL storage, in-memory idempotency) if Kafka/Redis/PostgreSQL are not reachable.

```bash
cp .env.example .env
docker compose up --build
```

---

## 4. Scaling & production evolution (design-only)

The following are **documented but not implemented** in the prototype:
- **Kubernetes deployment & autoscaling:** stateless API pods behind an ingress; HPA on CPU/request latency; Kafka consumer group scaling by partition count.
- **Multi-region deployment:** active-passive or active-active with regional Kafka clusters and replicated PostgreSQL.
- **Distributed fault tolerance & disaster recovery:** multi-AZ Kafka, PostgreSQL streaming replication, backup/restore of model artifacts.
- **Model registry & experiment tracking:** MLflow or similar to version models, track experiments, and gate promotions.
- **Drift detection & delayed-label monitoring:** Evidently or similar to monitor feature/prediction drift and compare predictions against delayed fraud labels.
- **PySpark offline feature engineering:** for large-scale historical feature computation beyond single-node pandas.
- **Cryptocurrency graph pipeline:** separate graph-based detection pipeline (design-only, per boundaries).

---

## 5. Security considerations

- No actual card numbers, customer IDs, or merchant names are used, stored, or logged.
- Full transaction payloads are **not** logged; only metadata (event id, transaction id, probability, decision).
- Secrets via environment variables; `.env` is gitignored.
- Pydantic input validation; enforce payload-size limits at ingress in production.
- Model artifact + feature-schema versioning for auditability and rollback.
- Correlation IDs on all log lines for traceability.
