"""Risk decision engine: APPROVE / REVIEW / BLOCK."""

from __future__ import annotations

from dataclasses import dataclass

from common.logging import get_logger

logger = get_logger(__name__)

APPROVE = "APPROVE"
REVIEW = "REVIEW"
BLOCK = "BLOCK"

LOW = "LOW"
MEDIUM = "MEDIUM"
HIGH = "HIGH"


@dataclass(frozen=True)
class Decision:
    decision: str
    risk_band: str
    probability: float
    threshold_review: float
    threshold_block: float


class RiskDecisionEngine:
    def __init__(self, review_probability: float = 0.4, block_probability: float = 0.8) -> None:
        if not (0.0 <= review_probability <= block_probability <= 1.0):
            raise ValueError("Require 0 <= review_probability <= block_probability <= 1")
        self.review_probability = review_probability
        self.block_probability = block_probability
        logger.info(
            "decision_engine_configured",
            extra={"review_probability": review_probability, "block_probability": block_probability},
        )

    def decide(self, probability: float) -> Decision:
        p = float(probability)
        if p < 0.0 or p > 1.0:
            raise ValueError(f"probability must be in [0, 1], got {p}")
        if p >= self.block_probability:
            decision = BLOCK
            band = HIGH
        elif p >= self.review_probability:
            decision = REVIEW
            band = MEDIUM
        else:
            decision = APPROVE
            band = LOW
        return Decision(
            decision=decision,
            risk_band=band,
            probability=p,
            threshold_review=self.review_probability,
            threshold_block=self.block_probability,
        )
