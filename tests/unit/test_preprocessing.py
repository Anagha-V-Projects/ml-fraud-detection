"""Unit tests for the feature preprocessing pipeline."""

import numpy as np
import pandas as pd
import pytest

from features.preprocessing import Preprocessor, make_feature_frame


def test_fit_only_on_train_does_not_leak(synthetic_transactions, feature_columns, categorical_columns):
    train = synthetic_transactions.iloc[:150].copy()
    valid = synthetic_transactions.iloc[150:].copy()

    pre = Preprocessor(categorical_columns=categorical_columns)
    pre.fit(train[feature_columns])

    X_train = pre.transform(train[feature_columns])
    X_valid = pre.transform(valid[feature_columns])

    assert X_train.shape[1] == X_valid.shape[1]
    assert not np.isnan(X_train).any()
    assert not np.isnan(X_valid).any()


def test_unknown_category_at_inference(synthetic_transactions, feature_columns, categorical_columns):
    train = synthetic_transactions.iloc[:150].copy()
    pre = Preprocessor(categorical_columns=categorical_columns)
    pre.fit(train[feature_columns])

    unseen = pd.DataFrame([{
        "ProductCD": "ZZZ_UNSEEN",
        "card1": 5000.0,
        "card2": 10.0,
        "addr1": 100.0,
        "P_emaildomain": "never-seen.com",
        "DeviceType": "tablet",
    }])
    X = pre.transform(unseen)
    assert X.shape[1] == pre.transform(train[feature_columns]).shape[1]
    assert not np.isnan(X).any()


def test_missing_values_imputed(synthetic_transactions, feature_columns, categorical_columns):
    train = synthetic_transactions.iloc[:150].copy()
    train.loc[0:5, "card1"] = np.nan
    train.loc[0:5, "ProductCD"] = np.nan
    pre = Preprocessor(categorical_columns=categorical_columns)
    pre.fit(train[feature_columns])
    X = pre.transform(train[feature_columns])
    assert not np.isnan(X).any()


def test_make_feature_frame_fills_absent_with_nan(synthetic_transactions, feature_columns):
    frame = make_feature_frame(synthetic_transactions, feature_columns + ["absent_col"])
    assert "absent_col" in frame.columns
    assert frame["absent_col"].isna().all()
