"""Feature preprocessing for the fraud model.

This module turns raw transaction data (a mix of numbers and categories) into a
format the machine learning model can consume. The most important rule is:

**Fit on training data only, then transform both training and inference data.**

This prevents "data leakage" — where information from the validation/test set
influences how we prepare the training features — which would make the model look
better than it really is.

How preprocessing works:
1. Numeric columns: missing values filled with the median (computed on train only).
2. Categorical columns: missing values replaced with a "__missing__" token, then
   one-hot encoded. Unknown categories at inference time are ignored gracefully.

The fitted preprocessor is saved with the model artifact so inference applies the
exact same transformation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from common.logging import get_logger

logger = get_logger(__name__)

MAGIC_MISSING = "__missing__"


def _categorical_to_str(X):
    """Cast a categorical block to string, converting missing values to a
    dedicated token so OneHotEncoder never sees mixed float/str input."""
    X = np.asarray(X, dtype=object)
    out = np.empty_like(X, dtype=object)
    for i in range(X.shape[1]):
        col = X[:, i]
        mask = pd.isna(col)
        stringified = col.astype(str)
        stringified[mask] = MAGIC_MISSING
        out[:, i] = stringified
    return out


@dataclass
class PreprocessingArtifact:
    preprocessor: ColumnTransformer
    feature_schema_version: str
    numeric_features: list[str]
    categorical_features: list[str]
    feature_names_out: list[str]


def _infer_feature_types(X: pd.DataFrame, categorical_columns: list[str]) -> tuple[list[str], list[str]]:
    categorical = [c for c in categorical_columns if c in X.columns]
    # Any remaining object/string column must also be treated as categorical so it
    # never reaches the numeric median imputer (which would fail on strings).
    object_cols = [c for c in X.columns if c not in categorical and X[c].dtype == object]
    categorical = categorical + object_cols
    numeric = [c for c in X.columns if c not in categorical]
    return numeric, categorical


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("to_str", FunctionTransformer(_categorical_to_str, validate=False)),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                    min_frequency=20,
                ),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )
    return preprocessor


class Preprocessor:
    """Wraps fit/transform and persists the fitted ColumnTransformer + schema.

    Usage:

        pre = Preprocessor(categorical_columns=["ProductCD", "DeviceType"])
        pre.fit(X_train)                 # learn medians and categories from train
        X_train_transformed = pre.transform(X_train)
        X_valid_transformed = pre.transform(X_valid)   # same transform, no refit
        pre.save("preprocessor.joblib")  # save for inference later
    """

    def __init__(self, categorical_columns: list[str], feature_schema_version: str = "v1") -> None:
        self.categorical_columns = list(categorical_columns)
        self.feature_schema_version = feature_schema_version
        self.preprocessor: ColumnTransformer | None = None
        self.numeric_features: list[str] = []
        self.categorical_features: list[str] = []
        self.feature_names_out: list[str] = []
        self._fitted = False

    def fit(self, X: pd.DataFrame) -> "Preprocessor":
        """Learn preprocessing parameters (medians, categories) from X.

        Must be called on training data only.
        """
        self.numeric_features, self.categorical_features = _infer_feature_types(
            X, self.categorical_columns
        )
        self.preprocessor = build_preprocessor(self.numeric_features, self.categorical_features)
        self.preprocessor.fit(X)
        try:
            self.feature_names_out = list(self.preprocessor.get_feature_names_out())
        except Exception:  # pragma: no cover - older sklearn fallback
            self.feature_names_out = [f"f{i}" for i in range(self.preprocessor.transform(X).shape[1])]
        self._fitted = True
        logger.info(
            "preprocessor_fitted",
            extra={
                "numeric_features": len(self.numeric_features),
                "categorical_features": len(self.categorical_features),
                "output_features": len(self.feature_names_out),
                "schema_version": self.feature_schema_version,
            },
        )
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Apply the learned transformation to X.

        Raises RuntimeError if fit() hasn't been called yet.
        """
        if not self._fitted or self.preprocessor is None:
            raise RuntimeError("Preprocessor is not fitted. Call fit() on training data first.")
        return self.preprocessor.transform(X)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        """Convenience: fit on X, then transform X. Use on training data only."""
        self.fit(X)
        return self.transform(X)

    def save(self, path: str | Path) -> None:
        """Persist the fitted preprocessor to disk using joblib."""
        if not self._fitted:
            raise RuntimeError("Cannot save an unfitted preprocessor")
        artifact = PreprocessingArtifact(
            preprocessor=self.preprocessor,  # type: ignore[arg-type]
            feature_schema_version=self.feature_schema_version,
            numeric_features=self.numeric_features,
            categorical_features=self.categorical_features,
            feature_names_out=self.feature_names_out,
        )
        joblib.dump(artifact, path)
        logger.info("preprocessor_saved", extra={"path": str(path)})

    @classmethod
    def load(cls, path: str | Path) -> "Preprocessor":
        """Load a previously saved Preprocessor from disk."""
        artifact: PreprocessingArtifact = joblib.load(path)
        inst = cls(
            categorical_columns=artifact.categorical_features,
            feature_schema_version=artifact.feature_schema_version,
        )
        inst.preprocessor = artifact.preprocessor
        inst.numeric_features = artifact.numeric_features
        inst.categorical_features = artifact.categorical_features
        inst.feature_names_out = artifact.feature_names_out
        inst._fitted = True
        logger.info("preprocessor_loaded", extra={"path": str(path)})
        return inst


def make_feature_frame(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Select model feature columns, filling absent ones with NaN."""
    frame = pd.DataFrame(index=df.index)
    for col in feature_columns:
        frame[col] = df[col] if col in df.columns else np.nan
    return frame
