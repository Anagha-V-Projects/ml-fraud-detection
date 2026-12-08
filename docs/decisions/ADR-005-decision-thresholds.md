# ADR-005: Configurable APPROVE/REVIEW/BLOCK thresholds (not 0.5)

**Status:** Accepted (implemented)
**Date:** 2026-12-06
**Author:** ML Engineer

## Context
IEEE-CIS is ~3.5% fraud. A 0.5 probability threshold would label nearly everything legitimate and achieve ~96.5% accuracy while catching almost no fraud — accuracy is misleading. Thresholds must reflect a business constraint (review capacity / false-positive tolerance).

## Decision
`RiskDecisionEngine` uses configurable `review_probability` and `block_probability` from `configs/thresholds.yaml`. The operating threshold for metric binarization is selected on validation by maximizing F1 (documented as a reproducible proxy for a review-capacity constraint). Labels `APPROVE`/`REVIEW`/`BLOCK` are explicitly prototype decision labels, not real authorization actions.

## Consequences
- **Positive:** Thresholds are explicit, auditable, and tied to a business constraint rather than an arbitrary 0.5.
- **Negative:** Requires re-derivation after retraining; validation-set F1 maximization is a simplification of a true review-capacity optimization.

## Alternatives considered
- Fixed 0.5 threshold: rejected — misleading on imbalanced data.
- Cost-sensitive threshold with explicit fraud-cost/review-cost matrix: considered but deferred to a later iteration (would need real cost inputs).
