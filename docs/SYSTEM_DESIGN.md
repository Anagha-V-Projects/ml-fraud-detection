# System Design — Fraud Detection & Risk Scoring

## What this project does

This is a prototype fraud detection system. It takes transaction data, runs it
through a machine learning model, and decides whether each transaction should be
**APPROVED**, **REVIEWED** by a human, or **BLOCKED**.

It is built on the IEEE-CIS Fraud Detection dataset (a public Kaggle dataset).
This is a learning/portfolio project — it does not process real payments or
prevent real-world fraud.

---

## How the pieces fit together

The system has two ways of scoring transactions:

### Path A: Real-time API (synchronous)

A client sends a transaction to `POST /predict`. The API:

1. Validates the input
2. Transforms the raw data into model features (using the preprocessor saved at
   training time)
3. Runs the model to get a fraud probability (0 to 1)
4. Applies the decision engine (APPROVE / REVIEW / BLOCK)
5. Saves an audit record
6. Returns the result to the client

### Path B: Event-driven (asynchronous, via Kafka)

Transactions are published to a Kafka topic. A consumer reads them, runs the same
scoring + decisioning pipeline, and saves the results. If a message is invalid
or fails repeatedly, it goes to a dead-letter queue (DLQ).

---

## Key design decisions (and why)

| Decision | Why |
|----------|-----|
| Fit preprocessor on train only | Prevents data leakage — test data must not influence how training data is prepared |
| Chronological split (by time) | Fraud patterns change over time; random splits let the model "peek" at the future |
| Model + preprocessor saved together | Guarantees inference uses the exact same transformation as training |
| PR-AUC as primary metric | Fraud is rare; accuracy is misleading on imbalanced data |
| Configurable thresholds (not 0.5) | Lets the business tune how aggressive the fraud rules are |
| PostgreSQL + JSONL fallback | System keeps working even without a database |
| event_id idempotency | Same transaction processed twice is skipped, not double-scored |

---

## What's NOT in this project (by design)

The following are documented but not implemented, to keep the project focused:

- Kubernetes deployment and autoscaling
- MLflow model registry / experiment tracking
- Drift detection and delayed-label monitoring
- PySpark for large-scale feature engineering
- Multi-region deployment
- Separate cryptocurrency detection pipeline

These would be added as the system grows beyond a single-server prototype.

---

## Diagram files

- `docs/architecture.mmd` — overall system architecture (Mermaid)
- `docs/data-flow.mmd` — request/event flow through the system (Mermaid)
- `docs/ml-pipeline.mmd` — training pipeline from data to saved model (Mermaid)

You can view Mermaid diagrams at https://mermaid.live or in any editor with Mermaid
preview support (e.g. VS Code with the Mermaid extension).