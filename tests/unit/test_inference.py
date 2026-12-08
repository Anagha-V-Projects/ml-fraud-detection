"""Unit tests for model inference (uses a tiny fitted bundle built in the test)."""

import joblib
import numpy as np
import pandas as pd
import pytest

from inference.model import FraudInference
from models.artifact import ModelBundle
from features.preprocessing import Preprocessor
from sklearn.linear_model import LogisticRegression


def _make_bundle(tmp_path):
    rng = np.random.default_rng(0)
    n = 100
    X = pd.DataFrame({
        "card1": rng.normal(5000, 2000, size=n),
        "ProductCD": rng.choice(["W", "H"], size=n),
    })
    y = (X["card1"] > 6000).astype(int)
    pre = Preprocessor(categorical_columns=["ProductCD"])
    pre.fit(X)
    Xt = pre.transform(X)
    model = LogisticRegression().fit(Xt, y)
    bundle = ModelBundle(
        model=model,
        preprocessor=pre,
        feature_columns=["card1", "ProductCD"],
        feature_schema_version="v1",
        model_version="test-v1",
        target_column="isFraud",
        thresholds={"block_probability": 0.8, "review_probability": 0.4, "operating_threshold": 0.4},
    )
    path = tmp_path / "model.joblib"
    joblib.dump(bundle, path)
    return path


def test_predict_proba_range(tmp_path):
    path = _make_bundle(tmp_path)
    inf = FraudInference.from_artifact(path)
    p = inf.predict_proba({"card1": 7000.0, "ProductCD": "W"})
    assert 0.0 <= p <= 1.0


def test_missing_feature_imputed(tmp_path):
    path = _make_bundle(tmp_path)
    inf = FraudInference.from_artifact(path)
    # card1 missing -> imputed; ProductCD missing -> handled.
    p = inf.predict_proba({})
    assert 0.0 <= p <= 1.0


def test_batch_predict(tmp_path):
    path = _make_bundle(tmp_path)
    inf = FraudInference.from_artifact(path)
    probs = inf.predict_batch([{"card1": 7000.0}, {"card1": 3000.0}])
    assert len(probs) == 2
    assert probs[0] > probs[1]  # higher card1 -> higher fraud prob in this synthetic rule
