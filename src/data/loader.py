"""IEEE-CIS dataset loading, merging, and splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from common.logging import get_logger

logger = get_logger(__name__)


@dataclass
class RawDataset:
    train_transaction: pd.DataFrame
    train_identity: pd.DataFrame
    test_transaction: pd.DataFrame
    test_identity: pd.DataFrame


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    df = pd.read_csv(path)
    logger.info("loaded_csv", extra={"path": str(path), "rows": len(df), "cols": df.shape[1]})
    return df


def load_raw(data_dir: str | Path) -> RawDataset:
    data_dir = Path(data_dir)
    return RawDataset(
        train_transaction=_read_csv(data_dir / "train_transaction.csv"),
        train_identity=_read_csv(data_dir / "train_identity.csv"),
        test_transaction=_read_csv(data_dir / "test_transaction.csv"),
        test_identity=_read_csv(data_dir / "test_identity.csv"),
    )


def merge_identity(transaction: pd.DataFrame, identity: pd.DataFrame) -> pd.DataFrame:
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
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def split_train_test(df: pd.DataFrame, time_column: str, test_fraction: float = 0.2):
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
    if target_column not in df.columns:
        raise ValueError(f"target_column {target_column!r} not in dataframe")
    y = df[target_column].astype(int)
    feature_cols = [c for c in df.columns if c not in exclude and c != target_column]
    X = df[feature_cols].copy()
    return X, y, feature_cols


def class_balance(y) -> dict:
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
