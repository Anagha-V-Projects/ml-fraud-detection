# Fraud Detection & Risk Scoring

A beginner-friendly, end-to-end prototype for detecting fraudulent transactions.
Built with Python, scikit-learn, LightGBM, FastAPI, and Kafka.

> **⚠️ This is a learning/prototype project.** It does not process real payments,
> handle real card numbers, or prevent real-world fraud. The APPROVE / REVIEW /
> BLOCK labels are prototype risk bands only.

---

## What this project does

It takes transaction data, trains a machine learning model to spot fraud, and
exposes the model through a web API. For every transaction, the system outputs:

1. A **fraud probability** (0 to 1)
2. A **risk band** (LOW / MEDIUM / HIGH)
3. A **decision** (APPROVE / REVIEW / BLOCK)

There are two ways to use it:

- **Real-time API:** Send a transaction via `POST /predict` and get an instant decision back.
- **Event-driven:** Publish transactions to Kafka and have a consumer score them asynchronously.

---

## Project structure

```
fraud-detection/
├── README.md            # You are here
├── LICENSE              # MIT license
├── requirements.txt     # Python dependencies
├── pyproject.toml       # Python project config (alternative to requirements.txt)
├── .env.example         # Copy to .env and fill in your values
├── .gitignore           # Files not committed to git
├── docker-compose.yml   # Local dev: Kafka, Redis, PostgreSQL, API
├── Dockerfile           # Container for the API
├── configs/
│   ├── model.yaml       # Model versions, feature lists, hyperparameters
│   └── thresholds.yaml  # APPROVE / REVIEW / BLOCK cutoffs
├── data/
│   ├── README.md        # How to get the IEEE-CIS dataset
│   └── .gitkeep         # Placeholder — put your CSVs in data/raw/
├── docs/
│   ├── SYSTEM_DESIGN.md # Simple system design overview
│   ├── COMPONENTS.md    # Each part explained in plain English
│   ├── architecture.mmd # Architecture diagram (Mermaid)
│   ├── data-flow.mmd    # Data flow diagram (Mermaid)
│   └── ml-pipeline.mmd  # Training pipeline diagram (Mermaid)
├── scripts/
│   ├── train.py         # Train models
│   ├── evaluate.py      # Evaluate on held-out test set
│   └── publish_events.py # Publish sample events to Kafka
├── src/
│   ├── common/          # config.py + logging.py
│   ├── data/            # loader.py + schema.py
│   ├── features/        # preprocessing.py
│   ├── models/          # artifact.py + metrics.py
│   ├── inference/       # model.py (FraudInference)
│   ├── decisioning/     # engine.py (APPROVE/REVIEW/BLOCK)
│   ├── events/          # producer.py + consumer.py (Kafka)
│   ├── storage/         # predictions.py (audit log)
│   └── api/             # app.py (FastAPI)
└── tests/
    ├── unit/            # Unit tests for each component
    └── integration/     # End-to-end event → prediction test
```
## Quick start

### 1. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Set up environment variables

```bash
cp .env.example .env
```

Open `.env` and set `DATA_DIR` to the folder where you extracted the IEEE-CIS CSV files. The other defaults work for a first run.

### 3. Run the tests (no dataset needed)

```bash
PYTHONPATH=src python3 -m pytest tests/ -q
```

You should see **22 tests passing**. These use synthetic data, so you don't need the real dataset to verify the code works.

### 4. Get the dataset

The model is trained on the [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) dataset. Download it from Kaggle, extract the CSVs, and place them in `data/raw/`:

```
data/raw/
├── train_transaction.csv
├── train_identity.csv
├── test_transaction.csv
└── test_identity.csv
```

See `data/README.md` for more details.

### 5. Train the model

```bash
DATA_DIR=./data/raw MODEL_DIR=./models/artifacts MODEL_VERSION=v1 \
  PYTHONPATH=src python3 scripts/train.py
```

This trains a Logistic Regression and a LightGBM model, picks the better one,
and saves it to `models/artifacts/model_v1.joblib`.

### 6. Evaluate on the held-out test set

```bash
DATA_DIR=./data/raw MODEL_DIR=./models/artifacts MODEL_VERSION=v1 \
  PYTHONPATH=src python3 scripts/evaluate.py
```

This writes metrics to `models/eval_report_test.json`.

### 7. Start the API

```bash
MODEL_DIR=./models/artifacts MODEL_VERSION=v1 \
  PYTHONPATH=src uvicorn api.app:app --host 0.0.0.0 --port 8000
```

### 8. Try it out

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"event_id":"evt-demo-1","transaction":{"card1":7000,"ProductCD":"W","TransactionID":"T-DEMO-1"}}'
```

You'll get back something like:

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

Also try:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/ready
```

---

## Using Docker

If you have Docker and Docker Compose, you can run the whole stack (Kafka, Redis, PostgreSQL, API) with one command:

```bash
cp .env.example .env
# Edit .env if needed, then:
docker compose up --build
```

The API container trains on startup, then serves on port 8000.

---

## How the system works (simple version)

```
Transaction → Preprocessing → Model (fraud probability) → Decision (APPROVE/REVIEW/BLOCK) → Save audit record
```

Both the API and the Kafka consumer follow this same flow. See `docs/COMPONENTS.md`
for a plain-English explanation of each part, and `docs/SYSTEM_DESIGN.md` for the
overall design.

---

## Configuration

| File | Purpose |
|------|---------|
| `configs/model.yaml` | Model versions, feature lists, hyperparameters |
| `configs/thresholds.yaml` | APPROVE / REVIEW / BLOCK probability cutoffs |
| `.env` | Environment variables (DATA_DIR, MODEL_DIR, DB credentials, etc.) |

---

## Running tests

```bash
PYTHONPATH=src python3 -m pytest tests/ -q
```

- **Unit tests:** test each component in isolation (synthetic data, no dataset needed)
- **Integration test:** tests the full event → prediction → audit record flow

---

## License

MIT License. See `LICENSE` for details.

---

## Disclaimer

This is a prototype for learning and portfolio purposes. It is not a production
payment authorization system and does not integrate with any real payment network.

