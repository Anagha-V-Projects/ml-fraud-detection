"""Pytest configuration: ensures `src` is importable and provides small synthetic
fixtures that mirror the IEEE-CIS schema so unit tests run without the 600MB dataset.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Make `src` importable when running pytest from the repo root.
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture
def synthetic_transactions():
    """A small transaction frame with numeric + categorical features and a target."""
    rng = np.random.default_rng(42)
    n = 200
    df = pd.DataFrame({
        "TransactionID": [f"T{i}" for i in range(n)],
        "TransactionDT": rng.integers(0, 100000, size=n),
        "ProductCD": rng.choice(["W", "H", "C", "S"], size=n),
        "card1": rng.integers(1000, 20000, size=n).astype(float),
        "card2": rng.integers(1, 50, size=n).astype(float),
        "addr1": rng.integers(1, 500, size=n).astype(float),
        "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", "unknown"], size=n),
        "DeviceType": rng.choice(["desktop", "mobile"], size=n),
        "isFraud": (rng.random(n) < 0.2).astype(int),
    })
    return df


@pytest.fixture
def feature_columns():
    return ["ProductCD", "card1", "card2", "addr1", "P_emaildomain", "DeviceType"]


@pytest.fixture
def categorical_columns():
    return ["ProductCD", "P_emaildomain", "DeviceType"]


@pytest.fixture
def cfg_dict():
    return {
        "target_column": "isFraud",
        "time_column": "TransactionDT",
        "drop_columns": ["TransactionID", "TransactionDT"],
        "categorical_columns": ["ProductCD", "P_emaildomain", "DeviceType"],
    }
