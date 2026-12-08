"""Versioned model artifact bundle.

A ModelBundle is a single file that packages everything needed to serve fraud
predictions:

- The trained model (e.g. LightGBM or Logistic Regression)
- The fitted preprocessor (how raw columns were transformed at training time)
- The list of feature columns the model expects
- The model version and feature schema version (for traceability)
- The decision thresholds (APPROVE / REVIEW / BLOCK cutoffs)

Saving all of this together guarantees that inference applies the exact same
transformation that was used during training. It also lets us record which model
version made each prediction, which is important for auditing fraud decisions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib

from common.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ModelBundle:
    """A versioned, self-contained model artifact.

    Attributes
    ----------
    model:
        The fitted scikit-learn / LightGBM estimator.
    preprocessor:
        The fitted ColumnTransformer used to turn raw transaction dicts into
        model-ready features.
    feature_columns:
        Ordered list of feature column names the model was trained on.
    feature_schema_version:
        Version string for the feature schema (e.g. "v1").
    model_version:
        Version string for the model artifact (e.g. "v1").
    target_column:
        Name of the target column (e.g. "isFraud").
    thresholds:
        Decision thresholds used by the risk engine.
    metadata:
        Extra information (training date, metrics, dataset notes, etc.).
    """

    model: Any
    preprocessor: Any
    feature_columns: list[str]
    feature_schema_version: str
    model_version: str
    target_column: str
    thresholds: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        """Persist the bundle to disk using joblib.

        Creates the parent directory if it doesn't exist.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info(
            "model_bundle_saved",
            extra={
                "path": str(path),
                "model_version": self.model_version,
                "schema_version": self.feature_schema_version,
                "n_features": len(self.feature_columns),
            },
        )

    @classmethod
    def load(cls, path: str | Path) -> "ModelBundle":
        """Load a previously saved ModelBundle from disk."""
        bundle: ModelBundle = joblib.load(path)
        logger.info(
            "model_bundle_loaded",
            extra={
                "path": str(path),
                "model_version": bundle.model_version,
                "schema_version": bundle.feature_schema_version,
            },
        )
        return bundle