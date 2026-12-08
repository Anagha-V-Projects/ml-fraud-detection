"""Model inference.

Loads a saved ModelBundle and applies the exact training-time preprocessing
before scoring a transaction. This module is used by both the FastAPI /predict
endpoint and the Kafka consumer.

Key property: inference uses the *fitted* preprocessor from training (transform
only, no refit), so the same transformations are applied consistently.
"""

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
    """Result of scoring a single transaction."""

    transaction_id: str
    fraud_probability: float
    model_version: str
    feature_schema_version: str
    features_used: int


class FraudInference:
    """Loads a ModelBundle and scores transaction dictionaries.

    Attributes
    ----------
    bundle:
        The loaded ModelBundle (model + preprocessor + metadata).
    feature_columns:
        Ordered list of feature columns the model expects.
    model:
        The fitted estimator.
    preprocessor:
        The fitted preprocessor (transform only at inference time).
    """

    def __init__(self, bundle: ModelBundle, feature_columns: list[str] | None = None) -> None:
        self.bundle = bundle
        self.feature_columns = list(feature_columns or bundle.feature_columns)
        self.model = bundle.model
        self.preprocessor = bundle.preprocessor

    @classmethod
    def from_artifact(cls, path: str | Path) -> "FraudInference":
        """Create a FraudInference from a saved ModelBundle file on disk."""
        bundle = ModelBundle.load(path)
        return cls(bundle)

    def predict_proba(self, transaction: dict[str, Any]) -> float:
        """Score a single transaction dictionary.

        Parameters
        ----------
        transaction:
            A dict mapping raw feature column names to values (e.g.
            {"card1": 7000, "ProductCD": "W"}). Missing columns become NaN and
            are imputed during preprocessing.

        Returns
        -------
        float
            Fraud probability clamped to [0, 1].
        """
        df = pd.DataFrame([transaction])
        # Align to model feature columns; missing columns become NaN (imputed at transform).
        frame = pd.DataFrame(index=df.index)
        for col in self.feature_columns:
            frame[col] = df[col] if col in df.columns else np.nan
        X = self.preprocessor.transform(frame)
        prob = float(self.model.predict_proba(X)[:, 1][0])
        return min(max(prob, 0.0), 1.0)

    def predict_batch(self, transactions: list[dict[str, Any]]) -> list[float]:
        """Score a list of transaction dictionaries in one batch.

        Parameters
        ----------
        transactions:
            List of transaction dicts.

        Returns
        -------
        list of float
            Fraud probabilities, one per input transaction, clamped to [0, 1].
        """
        if not transactions:
            return []
        df = pd.DataFrame(transactions)
        frame = pd.DataFrame(index=df.index)
        for col in self.feature_columns:
            frame[col] = df[col] if col in df.columns else np.nan
        X = self.preprocessor.transform(frame)
        probs = self.model.predict_proba(X)[:, 1]
        return [float(min(max(p, 0.0), 1.0)) for p in probs]
