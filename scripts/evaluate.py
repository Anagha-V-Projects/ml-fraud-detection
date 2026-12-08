"""Final evaluation on the held-out IEEE-CIS test set (untouched during training).

Loads the saved ModelBundle, applies the fitted preprocessor (no refitting),
scores the test partition, and writes a metrics report. This is the only place
the test set is used.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from common.config import load_config, get_env
from common.logging import configure_logging, get_logger
from data.loader import load_raw, merge_identity, separate_features_target, class_balance
from features.preprocessing import Preprocessor
from models.artifact import ModelBundle
from models.metrics import compute_metrics

logger = get_logger(__name__)

REPORT_PATH = Path("models/eval_report_test.json")


def main() -> None:
    configure_logging(level=get_env("LOG_LEVEL", "INFO"))
    cfg = load_config()

    data_dir = get_env("DATA_DIR", "./data/raw")
    model_dir = get_env("MODEL_DIR", "./models/artifacts")
    model_version = get_env("MODEL_VERSION", "v1")

    artifact_path = Path(model_dir) / f"model_{model_version}.joblib"
    if not artifact_path.exists():
        artifact_path = Path(model_dir) / "model.joblib"
    bundle: ModelBundle = ModelBundle.load(artifact_path)

    ds = load_raw(data_dir)
    test = merge_identity(ds.test_transaction, ds.test_identity)
    logger.info("test_merged", extra={"rows": len(test), "cols": test.shape[1]})

    bal = class_balance(test[cfg.target_column])
    logger.info("test_class_balance", extra=bal)

    exclude_cols = cfg.drop_columns + [cfg.target_column]
    X_test_df, y_test, _ = separate_features_target(test, cfg.target_column, exclude_cols)

    # Use the feature columns recorded at training time (exact schema).
    X_test_df = X_test_df[bundle.feature_columns]

    preprocessor = bundle.preprocessor
    X_test = preprocessor.transform(X_test_df)

    y_prob = bundle.model.predict_proba(X_test)[:, 1]
    threshold = bundle.thresholds.get("operating_threshold", cfg.operating_threshold)
    metrics = compute_metrics(y_test, y_prob, threshold=threshold)

    report = {
        "model_version": bundle.model_version,
        "feature_schema_version": bundle.feature_schema_version,
        "dataset": "IEEE-CIS Fraud Detection (held-out test set)",
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "class_balance_test": bal,
        "operating_threshold": threshold,
        "metrics": metrics.to_dict(),
        "note": "Test set was not used during training or validation.",
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2))
    logger.info("evaluate_complete", extra={"report": str(REPORT_PATH), **metrics.to_dict()})


if __name__ == "__main__":
    main()
