# Resume / Interview Writeup — Fraud Detection & Risk Scoring Platform

Use this to describe the project on a résumé and in interviews. It maps directly to fraud/ML-engineering responsibilities: data prep, feature building, model training/evaluation, inference deployment, event-driven processing, and production system design.

---

## One-line summary

Built a portfolio prototype of a real-time fraud detection and risk scoring platform on the IEEE-CIS Fraud Detection dataset, covering the full ML lifecycle: preprocessing, model training/evaluation (Logistic Regression + LightGBM), a FastAPI inference service, an event-driven Kafka pipeline, a configurable risk decision engine, and prediction audit logging — with tests and Docker-based local dev.

---

## Suggested résumé bullet (under Projects)

**Fraud Detection & Risk Scoring Platform** — Python, scikit-learn, LightGBM, FastAPI, Kafka, Redis, PostgreSQL, Docker, pytest

- End-to-end prototype for transaction fraud scoring on the IEEE-CIS dataset (~590k records, ~3.5% fraud), including preprocessing, training/evaluation, inference, event-driven processing, and audit logging.
- Trained and compared a Logistic Regression baseline vs. a LightGBM tree model using PR-AUC, ROC-AUC, precision, recall, F1, and false-positive rate on a chronological (no-future-leakage) split; selected the best model by PR-AUC.
- Built a versioned model artifact bundling the fitted estimator, preprocessor, and feature schema so inference applies the exact training-time transformation.
- Exposed a FastAPI `/predict` endpoint returning fraud probability, risk band, and decision (APPROVE/REVIEW/BLOCK) with configurable thresholds, plus `/health` and `/ready` (liveness vs. readiness).
- Implemented a Kafka producer/consumer with a versioned event schema, Pydantic validation, `event_id` idempotency, retry + dead-letter-queue handling, and at-least-once delivery semantics.
- Wrote prediction audit records to PostgreSQL with a JSONL fallback; structured JSON logging with correlation IDs; secrets via environment variables only.
- Achieved 22 passing unit + integration tests, including an end-to-end event → prediction → audit-record test.

---

## Talking points by interview topic

### Data prep & feature engineering (IEEE-CIS)
- Loaded separate transaction and identity tables, left-joined on `TransactionID` without assuming every transaction has identity.
- Excluded `TransactionID` and `TransactionDT` from features to avoid leakage/memorization; used `TransactionDT` only for the chronological split.
- Handled heavy missingness and mixed-type categoricals robustly (median imputation for numeric; string cast + `__missing__` token + sparse one-hot with `handle_unknown='ignore'` for categorical).
- Documented dataset limitations: severe class imbalance (~3.5% fraud), incomplete identity coverage (~24%), relative (not real) time.

### Model training & evaluation (fraud-appropriate metrics)
- Trained Logistic Regression (baseline) and LightGBM (tree-based); selected best by PR-AUC.
- Used a chronological train/validation split and kept the held-out test set untouched until final evaluation.
- Reported PR-AUC, ROC-AUC, precision, recall, F1, FPR, and confusion matrix; explained why accuracy is misleading on imbalanced fraud data.
- Chose operating thresholds from validation against a review-capacity / false-positive constraint (not 0.5).

### Inference & decisioning
- FastAPI service with `/predict`, `/health` (liveness), `/ready` (readiness — checks model artifact loadability).
- Returns fraud probability, risk band (LOW/MEDIUM/HIGH), decision (APPROVE/REVIEW/BLOCK), model version, and request id.
- Prediction metadata logged (never the full raw payload); secrets via env vars; graceful shutdown.

### Event-driven processing
- Versioned Kafka event schema (`event_id`, `transaction_id`, `event_timestamp`, `event_time`, `source`, `schema_version`, `transaction`).
- Producer with `acks='all'` and retries; consumer validates via Pydantic, checks `event_id` idempotency (Redis `SETNX` or in-memory fallback), retries failed messages up to 3×, then dead-letters to `transactions.dlq.v1`.
- Explicitly documented at-least-once delivery (not exactly-once); idempotency makes duplicates safe.

### Production system design (documented, design-only)
- Described scaling strategy (stateless API, Kafka partitioning, PostgreSQL read replicas), security (no card numbers logged, env-var secrets), failure handling (JSONL fallback, DLQ), and design-only components (Kubernetes/autoscaling, MLflow model registry, drift detection, multi-region, PySpark offline features, crypto graph pipeline).

---

## Technologies demonstrated

Python 3.11 · pandas · scikit-learn · LightGBM · FastAPI · Pydantic · Kafka · Redis · PostgreSQL · Docker Compose · pytest · joblib · YAML/env configuration · structured JSON logging

---

## How to run the demo

```bash
cd /Users/anaghav/Downloads/ML_fraud_detection
python3 -m venv .venv && source .venv/bin/activate && pip install -e .
cp .env.example .env   # set DATA_DIR to extracted IEEE-CIS CSVs
PYTHONPATH=src python3 -m pytest tests/ -q            # 22 tests
DATA_DIR=./data/raw MODEL_DIR=./models/artifacts PYTHONPATH=src python3 scripts/train.py
DATA_DIR=./data/raw MODEL_DIR=./models/artifacts PYTHONPATH=src python3 scripts/evaluate.py
MODEL_DIR=./models/artifacts PYTHONPATH=src uvicorn api.app:app --port 8000
curl -X POST localhost:8000/predict -d '{"transaction":{"card1":7000,"ProductCD":"W"}}'
```
