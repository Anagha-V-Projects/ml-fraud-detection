# ADR-002: Chronological (time-based) train/validation split on TransactionDT

**Status:** Accepted (implemented)
**Date:** 2026-12-06
**Author:** ML Engineer

## Context
`TransactionDT` is a dataset-relative timedelta, not a real timestamp. A random split would mix early and late transactions across train and validation, leaking future information into history and overstating performance — unacceptable for fraud detection where temporal drift matters.

## Decision
Sort by `TransactionDT` and use the earliest 80% for training, latest 20% for validation (chronological). The held-out test set is evaluated separately and never touched during training. Preprocessing is fit only on the training partition.

## Consequences
- **Positive:** Realistic temporal evaluation; no future leakage; respects the nature of `TransactionDT`.
- **Negative:** Validation set may have a different class distribution than train; metrics reflect a specific time window.

## Alternatives considered
- Random split: rejected — leaks future information, overstates performance.
- K-fold time-series cross-validation: considered but not implemented; single chronological split is sufficient for a prototype baseline.
