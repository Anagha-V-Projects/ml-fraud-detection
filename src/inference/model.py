"""Model inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from common.logging import get_logger
from models.artifact import ModelBundle

logger = get_logger(__name__)


@dataclass
class InferenceResult:
    transaction_id: str
    fraud_probability: float
    model_version: str
    feature_schema_version: str
    features_used: int


class FraudInference:
    def __init__(self, bundle: ModelBundle, feature_columns: list[str] | None = None) -> None:
        self.bundle = bundle
        self.feature_columns = list(feature_columns or bundle.feature_columns)
        self.model = bundle.model
        self.preprocessor = bundle.preprocessor

    @classmethod
    def from_artifact(cls, path: str | Path) -> "FraudInference":
        bundle = ModelBundle.load(path)
        return cls(bundle)

    def _build_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        frame = pd.DataFrame(index=df.index)
        for col in self.feature_columns:
            frame[col] = df[col] if col in df.columns else np.nan
        return frame

    def predict_proba(self, transaction: dict[str, Any]) -> float:
        df = pd.DataFrame([transaction])
        X = self.preprocessor.transform(self._build_frame(df))
        prob = float(self.model.predict_proba(X)[:, 1][0])
        return min(max(prob, 0.0), 1.0)

    def predict_batch(self, transactions: list[dict[str, Any]]) -> list[float]:
        if not transactions:
            return []
        df = pd.DataFrame(transactions)
        X = self.preprocessor.transform(self._build_frame(df))
        probs = self.model.predict_proba(X)[:, 1]
        return [float(min(max(p, 0.0), 1.0)) for p in probs]
