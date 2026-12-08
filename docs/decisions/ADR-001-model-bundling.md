# ADR-001: Bundle model, preprocessor, and feature schema together

**Status:** Accepted (implemented)
**Date:** 2026-12-06
**Author:** ML Engineer

## Context
Inference must apply the exact training-time feature transformation (imputation medians, one-hot categories) to raw transaction attributes. If the model and preprocessor are versioned or stored separately, a mismatch at inference time would silently produce wrong probabilities.

## Decision
Persist a single `ModelBundle` (joblib) containing: fitted estimator, fitted `Preprocessor` (ColumnTransformer), feature columns, feature schema version, model version, target column, and decision thresholds. The API and Kafka consumer load one artifact and call `FraudInference.predict_proba`.

## Consequences
- **Positive:** Guaranteed training/inference transform consistency; atomic rollback by version; self-describing artifact.
- **Negative:** Artifact file is larger (preprocessor included); any change to preprocessing requires retraining and re-publishing the bundle.

## Alternatives considered
- Store model + preprocessor separately: rejected — coupling risk at inference.
- Feature store framework (e.g., Feast): rejected — out of scope for prototype (design-only).
