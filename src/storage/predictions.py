"""Durable prediction / audit logging."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common.logging import get_logger

logger = get_logger(__name__)

FALLBACK_FILE = Path("data/predictions.jsonl")


@dataclass
class PredictionRecord:
    event_id: str
    transaction_id: str
    model_version: str
    feature_schema_version: str
    fraud_probability: float
    decision: str
    risk_band: str
    created_at: str
    pg_available: bool = False


class PredictionStore:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.pg = None
        self._fallback_path = FALLBACK_FILE
        if self.enabled:
            self._try_connect_pg()
        if self.pg is None:
            self._fallback_path.parent.mkdir(parents=True, exist_ok=True)
            logger.info("store_using_fallback", extra={"path": str(self._fallback_path)})

    def _try_connect_pg(self) -> None:
        try:
            import psycopg2
            from psycopg2.extras import Json

            self.pg = psycopg2.connect(
                host=os.environ.get("PG_HOST", "localhost"),
                port=int(os.environ.get("PG_PORT", "5432")),
                dbname=os.environ.get("PG_DB", "fraud_detection"),
                user=os.environ.get("PG_USER", "fraud"),
                password=os.environ.get("PG_PASSWORD", "changeme"),
                connect_timeout=3,
            )
            self.pg.autocommit = True
            self._ensure_table()
            logger.info("store_using_postgres")
        except Exception as exc:  # noqa: BLE001
            logger.warning("postgres_unavailable_fallback", extra={"reason": str(exc)})
            self.pg = None

    def _ensure_table(self) -> None:
        table = os.environ.get("PG_TABLE", "model_predictions")
        with self.pg.cursor() as cur:  # type: ignore[union-attr]
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {table} (
                    id SERIAL PRIMARY KEY,
                    event_id TEXT NOT NULL,
                    transaction_id TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    feature_schema_version TEXT NOT NULL,
                    fraud_probability DOUBLE PRECISION NOT NULL,
                    decision TEXT NOT NULL,
                    risk_band TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL
                )
                """
            )

    def record(self, record: PredictionRecord) -> None:
        if not self.enabled:
            return
        payload = asdict(record)
        if self.pg is not None:
            try:
                import psycopg2
                table = os.environ.get("PG_TABLE", "model_predictions")
                with self.pg.cursor() as cur:
                    cur.execute(
                        f"""
                        INSERT INTO {table}
                        (event_id, transaction_id, model_version, feature_schema_version,
                         fraud_probability, decision, risk_band, created_at)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            payload["event_id"],
                            payload["transaction_id"],
                            payload["model_version"],
                            payload["feature_schema_version"],
                            payload["fraud_probability"],
                            payload["decision"],
                            payload["risk_band"],
                            payload["created_at"],
                        ),
                    )
                record.pg_available = True
                return
            except Exception as exc:  # noqa: BLE001
                logger.warning("pg_write_failed_fallback", extra={"reason": str(exc)})
                self.pg = None
        # JSONL fallback
        with self._fallback_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
