# Components — explained in simple terms

This document describes each part of the fraud detection system in plain English.
No prior knowledge of ML engineering is assumed.

---

## 1. Data loader (`src/data/loader.py`)

**What it does:** Reads the raw CSV files from disk and gets them ready for modeling.

**How it works:**
- Loads four CSV files: train/test transactions and train/test identity.
- Joins the identity table onto the transaction table using `TransactionID`. Not every
  transaction has identity data, so missing values are kept as empty (NaN) — we never
  invent data.
- Splits the data by time (chronological split), not randomly. This is important:
  fraud patterns change over time, and we don't want the model to "peek" at future
  transactions during training.

**Why it matters:** If you train and test on data mixed randomly in time, your model
will look better than it actually is in the real world.

---

## 2. Preprocessing (`src/features/preprocessing.py`)

**What it does:** Turns raw transaction data (a mix of numbers and categories) into
numbers that a machine learning model can understand.

**How it works:**
- **Numeric columns** (e.g. `card1`, `TransactionAmt`): missing values are filled
  with the median, computed from training data only.
- **Categorical columns** (e.g. `ProductCD`, `DeviceType`): missing values are
  replaced with a special token (`__missing__`), then converted into one-hot encoded
  columns. If a new category appears at inference time that wasn't seen in training,
  it's handled gracefully instead of crashing.

**Why it matters:** Models only understand numbers. Preprocessing is the translator.
It's fit on training data only to prevent "data leakage" (where test data influences
how training data is prepared).

## 3. Model training (`scripts/train.py`)

**What it does:** Trains machine learning models to predict whether a transaction is
fraudulent.

**How it works:**
- Trains two models: a **Logistic Regression** (simple baseline) and a **LightGBM**
  (tree-based model, usually more accurate).
- Evaluates both on a validation set using fraud-appropriate metrics (PR-AUC, ROC-AUC,
  precision, recall, F1, false-positive rate).
- Picks the better model and saves it as a single "bundle" file.

**Why accuracy isn't used:** Fraud is rare (~3.5% of transactions). A model that
guesses "not fraud" every time would be ~96.5% accurate but useless. We use metrics
that focus on catching the rare fraud cases.

---

## 4. Model bundle (`src/models/artifact.py`)

**What it does:** Packages everything needed to serve predictions into one file.

**What's inside:**
- The trained model
- The fitted preprocessor
- The list of feature columns
- Model version and feature schema version
- Decision thresholds

**Why it matters:** Saving everything together guarantees that inference uses the
exact same transformations as training. It also lets us track which model version
made each decision (important for auditing).

---

## 5. Inference (`src/inference/model.py`)

**What it does:** Loads a saved model bundle and produces a fraud probability (0 to 1)
for a single transaction.

**How it works:**
- Takes a dictionary of transaction attributes (e.g. `{"card1": 7000, "ProductCD": "W"}`)
- Aligns the columns to what the model expects
- Applies the saved preprocessor (transform only — no refitting)
- Returns the fraud probability, clamped between 0 and 1

**Why it matters:** This is the "brain" that scores transactions. It's used by both
the API and the Kafka consumer.

---

## 6. Decision engine (`src/decisioning/engine.py`)

**What it does:** Converts a fraud probability into a simple action:
**APPROVE**, **REVIEW**, or **BLOCK**.

**Rules:**

## 7. Inference API (`src/api/app.py`)

**What it does:** Exposes the fraud scoring model over HTTP so other systems can
call it.

**Endpoints:**
- `POST /predict` — send a transaction, get back a fraud probability + decision
- `GET /health` — check if the service is running
- `GET /ready` — check if the model is loaded and ready to serve

**Why it matters:** This makes the model accessible to other applications (mobile
apps, websites, backend services) without them needing to know anything about ML.

---

## 8. Event producer/consumer (`src/events/producer.py`, `src/events/consumer.py`)

**What it does:** Sends and receives transaction events through Apache Kafka.

**Producer:** Publishes transaction events to a Kafka topic. Each event has a unique
`event_id` so we can tell if the same transaction is sent twice.

**Consumer:** Reads events from Kafka and:
1. Validates the event format
2. Checks if we've already processed this `event_id` (skip duplicates)
3. Scores the transaction (inference)
4. Applies the decision (APPROVE/REVIEW/BLOCK)
5. Saves the result
6. Commits the Kafka offset

If a message fails 3 times, it's sent to a **dead-letter queue** (DLQ) so it doesn't
block other messages.

**Why it matters:** Kafka acts as a buffer. If the scoring system is temporarily
slow or down, events pile up in Kafka and are processed when the system recovers.

---

## 9. Prediction storage (`src/storage/predictions.py`)

**What it does:** Saves an audit record every time a fraud decision is made.

**What's saved:**
- Event ID, transaction ID
- Model version and feature schema version
- Fraud probability, decision, risk band
- Timestamp

**What's NOT saved:** Full transaction details, card numbers, customer names, or any
sensitive data.

**Backend:** PostgreSQL is the primary store. If PostgreSQL isn't available, records
are saved to a JSONL file (`data/predictions.jsonl`) so the system keeps working.

**Why it matters:** You need an audit trail of fraud decisions — for compliance,
investigation, and understanding how the model is performing over time.

---

## 10. Common (`src/common/config.py`, `src/common/logging.py`)

**What it does:** Shared utilities used by all other modules.

**Config:** Reads settings from YAML files (`configs/model.yaml`, `configs/thresholds.yaml`)
and environment variables. Secrets (database passwords, API keys) come from
environment variables only — never committed to code.

**Logging:** Writes structured JSON logs with a correlation ID on every line. The
correlation ID lets you trace a single transaction through the whole system (API →
inference → storage).

---

## 11. Scripts (`scripts/train.py`, `scripts/evaluate.py`, `scripts/publish_events.py`)

**What they do:** Command-line entry points for common tasks.

- `train.py` — trains models and saves the artifact
- `evaluate.py` — tests the model on the held-out test set
- `publish_events.py` — publishes sample transactions to Kafka (for demo/testing)

---

## 12. Tests (`tests/`)

**What they do:** Automatically check that each component works correctly.

**Types:**
- **Unit tests:** Test individual pieces (preprocessing, decision engine, inference,
  storage, API) in isolation.
- **Integration test:** Tests the full flow: event → validation → inference → decision
  → audit record.

Run them with: `PYTHONPATH=src python3 -m pytest tests/ -q`

---

## Data flow summary

```
Transaction arrives
        │
        ▼
┌─────────────────┐
│   Preprocessing │  ← turn raw data into model features
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Inference     │  ← model produces fraud probability (0-1)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Decision engine│  ← APPROVE / REVIEW / BLOCK
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Storage       │  ← save audit record
└─────────────────┘
```

Both the API and the Kafka consumer follow this same flow.
- Probability ≥ 0.80 → **BLOCK** (high risk — stop the transaction)
- 0.40 ≤ Probability < 0.80 → **REVIEW** (medium risk — flag for human review)
- Probability < 0.40 → **APPROVE** (low risk — let it through)

**Why it matters:** The model gives a probability, but the business needs a decision.
These thresholds are configurable so you can tighten or loosen fraud rules without
changing code.