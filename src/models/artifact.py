"""Versioned model artifact bundle."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib

from common.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ModelBundle:
    model: Any
    preprocessor: Any
    feature_columns: list[str]
    feature_schema_version: str
    model_version: str
    target_column: str
    thresholds: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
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
