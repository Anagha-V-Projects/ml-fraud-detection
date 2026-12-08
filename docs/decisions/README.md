# Architecture Decision Records

Index of ADRs:

| ADR | Title | Status |
|---|---|---|
| ADR-001 | Bundle model, preprocessor, and feature schema together | Accepted (implemented) |
| ADR-002 | Chronological train/validation split on TransactionDT | Accepted (implemented) |
| ADR-003 | PostgreSQL primary with JSONL file fallback for prediction logging | Accepted (implemented) |
| ADR-004 | At-least-once Kafka delivery with event_id idempotency (not exactly-once) | Accepted (implemented) |
| ADR-005 | Configurable APPROVE/REVIEW/BLOCK thresholds (not 0.5) | Accepted (implemented) |

---

# Component status: implemented / partially implemented / design-only

| Component | Status | Notes |
|---|---|---|
| Data exploration & preprocessing (pandas) | ✅ Implemented | `src/data/`, `src/features/` |
| Reproducible ML training pipeline | ✅ Implemented | `scripts/train.py` |
| Baseline Logistic Regression | ✅ Implemented | `scripts/train.py` |
| Tree-based model (LightGBM) | ✅ Implemented | `scripts/train.py` |
| FastAPI inference service | ✅ Implemented | `src/api/app.py` |
| Kafka producer | ✅ Implemented | `src/events/producer.py` |
| Kafka consumer (validate, idempotency, retry/DLQ) | ✅ Implemented | `src/events/consumer.py` |
| Risk decision engine (APPROVE/REVIEW/BLOCK) | ✅ Implemented | `src/decisioning/engine.py` |
| Prediction logging (PostgreSQL + JSONL fallback) | ✅ Implemented | `src/storage/predictions.py` |
| Docker-based local dev (docker-compose) | ✅ Implemented | `docker-compose.yml`, `Dockerfile` |
| Unit + integration tests (pytest) | ✅ Implemented | 22 tests passing |
| README with setup/run instructions | ✅ Implemented | `README.md` |
| Redis for online features / velocity counters | ⚠️ Partially | Redis in docker-compose; in-memory idempotency used; atomic counters/Lua not implemented |
| PostgreSQL durable audit log | ✅ Implemented (primary) | JSONL fallback when unavailable |
| PySpark offline feature engineering | ❌ Design-only | Documented in `docs/system-design.md` §6 |
| Kubernetes deployment & autoscaling | ❌ Design-only | Documented in `docs/architecture.md` §4 |
| Model registry / experiment tracking | ❌ Design-only | Documented as ADR alternative; not implemented |
| Drift detection & delayed-label monitoring | ❌ Design-only | Documented in `docs/architecture.md` §4 |
| Distributed fault tolerance & disaster recovery | ❌ Design-only | Documented in `docs/architecture.md` §4 |
| Multi-region deployment | ❌ Design-only | Documented in `docs/architecture.md` §4 |
| Cryptocurrency graph detection pipeline | ❌ Design-only | Documented per boundaries; not implemented |

Legend: ✅ Implemented and tested · ⚠️ Partially implemented · ❌ Design-only (documented, not built)
