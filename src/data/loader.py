"""Data loading for the IEEE-CIS fraud detection dataset.

This module handles reading the raw CSV files, merging the transaction and
identity tables, and splitting the data chronologically for training and
validation.

Key ideas:
- We load 4 CSV files: train/test transactions and train/test identity.
- We merge identity onto transactions with a LEFT JOIN. Not every transaction
  has identity info, so missing values are kept as NaN (we never invent data).
- We split by time (TransactionDT), not randomly. This prevents "future
  leakage" where the model could learn from transactions that happened later.
- We keep TransactionID and TransactionDT out of the model features to prevent
  the model from memorizing IDs or leaking time information.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from common.logging import get_logger

logger = get_logger(__name__)


@dataclass
class RawDataset:
    """Container for the four IEEE-CIS CSV files."""

    train_transaction: pd.DataFrame
    train_identity: pd.DataFrame
    test_transaction: pd.DataFrame
    test_identity: pd.DataFrame


def _read_csv(path: Path) -> pd.DataFrame:
    """Read a single CSV file and log its size."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    df = pd.read_csv(path)
    logger.info("loaded_csv", extra={"path": str(path), "rows": len(df), "cols": df.shape[1]})
    return df


def load_raw(data_dir: str | Path) -> RawDataset:
    """Load all four IEEE-CIS CSV files from a directory.

    Expected files:
    - train_transaction.csv
    - train_identity.csv
    - test_transaction.csv
    - test_identity.csv
    """
    data_dir = Path(data_dir)
    return RawDataset(
        train_transaction=_read_csv(data_dir / "train_transaction.csv"),
        train_identity=_read_csv(data_dir / "train_identity.csv"),
        test_transaction=_read_csv(data_dir / "test_transaction.csv"),
        test_identity=_read_csv(data_dir / "test_identity.csv"),
    )


def merge_identity(transaction: pd.DataFrame, identity: pd.DataFrame) -> pd.DataFrame:
    """Left-join identity information onto transactions.

    Identity coverage is incomplete in the IEEE-CIS dataset (many transactions
    have no matching identity record). A left join preserves every transaction
    and fills missing identity fields with NaN rather than inventing customer
    histories.
    """
    before = len(transaction)
    merged = transaction.merge(identity, on="TransactionID", how="left", suffixes=("", "_id"))
    missing_identity = merged["DeviceType"].isna().sum() if "DeviceType" in merged.columns else 0
    logger.info(
        "merged_identity",
        extra={
            "transactions": before,
            "result_rows": len(merged),
            "rows_without_identity": int(missing_identity),
        },
    )
    return merged


def validate_schema(df: pd.DataFrame, required: list[str], name: str) -> None:
    """Check that a dataframe contains all required columns.

    Raises ValueError listing any missing columns.
    """
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def split_train_test(df: pd.DataFrame, time_column: str, test_fraction: float = 0.2):
    """Split data chronologically into train and validation sets.

    We sort by `time_column` (TransactionDT) and take the earliest
    (1 - test_fraction) rows for training, the rest for validation.

    Why chronological? Fraud patterns change over time. A random split could put
    future transactions in the training set, letting the model "peek ahead" and
    overestimate its real-world performance. Sorting by time avoids this.

    Returns
    -------
    train, valid : tuple of pandas DataFrames
    """
    if time_column not in df.columns:
        raise ValueError(f"time_column {time_column!r} not in dataframe")
    ordered = df.sort_values(time_column).reset_index(drop=True)
    cut = int(len(ordered) * (1.0 - test_fraction))
    train = ordered.iloc[:cut].copy()
    valid = ordered.iloc[cut:].copy()
    logger.info(
        "chronological_split",
        extra={"train_rows": len(train), "valid_rows": len(valid), "time_column": time_column},
    )
    return train, valid


def separate_features_target(df: pd.DataFrame, target_column: str, exclude: list[str]) -> tuple:
    """Split a dataframe into features (X) and target (y).

    Columns listed in `exclude` (e.g. TransactionID, TransactionDT) are removed
    from X to prevent leakage and memorization.

    Returns
    -------
    X, y, feature_cols : tuple
        X is the feature dataframe, y is the target series, feature_cols is the
        list of feature column names.
    """
    if target_column not in df.columns:
        raise ValueError(f"target_column {target_column!r} not in dataframe")
    y = df[target_column].astype(int)
    feature_cols = [c for c in df.columns if c not in exclude and c != target_column]
    X = df[feature_cols].copy()
    return X, y, feature_cols


def class_balance(y) -> dict:
    """Compute class balance statistics for a target series.

    Returns a dict with total count, fraud count, legitimate count, and fraud
    rate. Useful for understanding how imbalanced the data is.
    """
    import numpy as np

    y = np.asarray(y)
    total = len(y)
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    return {
        "total": int(total),
        "fraud": pos,
        "legit": neg,
        "fraud_rate": float(pos / total) if total else 0.0,
    }
