"""Reproducible ML training pipeline.

Stage:
  1. Load IEEE-CIS train tables; left-join identity (incomplete coverage).
  2. Chronological train/validation split on TransactionDT (no random split).
  3. Fit preprocessing ONLY on the training partition.
  4. Train Logistic Regression (baseline) and LightGBM (tree-based).
  5. Evaluate on validation (PR-AUC, ROC-AUC, precision, recall, F1, FPR, CM).
  6. Persist the best model + preprocessor + feature schema as a versioned bundle.

The held-out TEST set is never touched here; it is evaluated separately by
scripts/evaluate.py.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

from common.config import load_config, get_env
from common.logging import configure_logging, get_logger
from data.loader import (
    load_raw,
    merge_identity,
    split_train_test,
    separate_features_target,
    class_balance,
)
from features.preprocessing import Preprocessor, make_feature_frame
from models.artifact import ModelBundle
from models.metrics import compute_metrics

logger = get_logger(__name__)

METRICS_REPORT = Path("models/eval_report_validation.json")
ARTIFACT_DIR = Path(get_env("MODEL_DIR", "./models/artifacts"))


def _feature_columns(df: pd.DataFrame, cfg) -> list[str]:
    exclude = set(cfg.drop_columns) | {cfg.target_column}
    return [c for c in df.columns if c not in exclude]


def main() -> None:
    configure_logging(level=get_env("LOG_LEVEL", "INFO"))
    cfg = load_config()

    data_dir = get_env("DATA_DIR", "./data/raw")
    ds = load_raw(data_dir)

    train = merge_identity(ds.train_transaction, ds.train_identity)
    logger.info("train_merged", extra={"rows": len(train), "cols": train.shape[1]})

    bal = class_balance(train[cfg.target_column])
    logger.info("train_class_balance", extra=bal)

    train_df, valid_df = split_train_test(train, cfg.time_column, test_fraction=0.2)

    exclude_cols = cfg.drop_columns + [cfg.target_column]
    X_train_df, y_train, _ = separate_features_target(train_df, cfg.target_column, exclude_cols)
    X_valid_df, y_valid, _ = separate_features_target(valid_df, cfg.target_column, exclude_cols)

    feature_cols = _feature_columns(train_df, cfg)

    # Fit preprocessing ONLY on training data.
    preprocessor = Preprocessor(
        categorical_columns=cfg.categorical_columns,
        feature_schema_version=cfg.feature_schema_version,
    )
    X_train = preprocessor.fit_transform(X_train_df)
    X_valid = preprocessor.transform(X_valid_df)

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=cfg.model["baseline"]["params"]["max_iter"],
            class_weight=cfg.model["baseline"]["params"]["class_weight"],
            n_jobs=1,
            random_state=cfg.model["baseline"]["params"]["random_state"],
            solver="lbfgs",
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=cfg.model["tree"]["params"]["n_estimators"],
            learning_rate=cfg.model["tree"]["params"]["learning_rate"],
            num_leaves=cfg.model["tree"]["params"]["num_leaves"],
            max_depth=cfg.model["tree"]["params"]["max_depth"],
            subsample=cfg.model["tree"]["params"]["subsample"],
            colsample_bytree=cfg.model["tree"]["params"]["colsample_bytree"],
            class_weight=cfg.model["tree"]["params"]["class_weight"],
            random_state=cfg.model["tree"]["params"]["random_state"],
            n_jobs=cfg.model["tree"]["params"]["n_jobs"],
            verbosity=cfg.model["tree"]["params"]["verbosity"],
        ),
    }

    results = {}
    for name, model in models.items():
        logger.info("training_model", extra={"model": name})
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_valid)[:, 1]
        best = _select_threshold(y_valid, y_prob)
        metrics = compute_metrics(y_valid, y_prob, threshold=best["threshold"])
        results[name] = {"model": model, "metrics": metrics, "threshold": best["threshold"]}
        logger.info("validation_metrics", extra={"model": name, **metrics.to_dict()})

    best_name = max(results, key=lambda n: results[n]["metrics"].pr_auc)
    best = results[best_name]
    logger.info("best_model_selected", extra={"model": best_name, "pr_auc": best["metrics"].pr_auc})

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = ARTIFACT_DIR / f"model_{cfg.model_version}.joblib"

    bundle = ModelBundle(
        model=best["model"],
        preprocessor=preprocessor,
        feature_columns=feature_cols,
        feature_schema_version=cfg.feature_schema_version,
        model_version=cfg.model_version,
        target_column=cfg.target_column,
        thresholds={
            "block_probability": cfg.block_probability,
            "review_probability": cfg.review_probability,
            "operating_threshold": best["threshold"],
        },
        metadata={
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "dataset": "IEEE-CIS Fraud Detection (train partition)",
            "best_model": best_name,
            "validation_metrics": best["metrics"].to_dict(),
            "all_validation_results": {n: results[n]["metrics"].to_dict() for n in results},
        },
    )
    bundle.save(artifact_path)
    preprocessor.save(ARTIFACT_DIR / f"preprocessor_{cfg.model_version}.joblib")

    report = {
        "model_version": cfg.model_version,
        "feature_schema_version": cfg.feature_schema_version,
        "dataset": "IEEE-CIS Fraud Detection",
        "split": "chronological on TransactionDT (train 80% / validation 20%)",
        "class_balance_train": bal,
        "selected_model": best_name,
        "operating_threshold": best["threshold"],
        "decision_thresholds": bundle.thresholds,
        "results": {n: results[n]["metrics"].to_dict() for n in results},
        "note": "Validation metrics only. Held-out test set evaluated by scripts/evaluate.py.",
    }
    METRICS_REPORT.parent.mkdir(parents=True, exist_ok=True)
    METRICS_REPORT.write_text(json.dumps(report, indent=2))
    logger.info("train_complete", extra={"artifact": str(artifact_path), "report": str(METRICS_REPORT)})


def _select_threshold(y_true, y_prob) -> dict:
    thresholds = np.linspace(0.05, 0.95, 19)
    best = {"threshold": 0.4, "f1": -1.0}
    from sklearn.metrics import f1_score
    y_true = np.asarray(y_true).astype(int)
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best["f1"]:
            best = {"threshold": float(t), "f1": float(f1)}
    return best


if __name__ == "__main__":
    main()
