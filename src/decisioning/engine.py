"""Risk decision engine.

This module turns a fraud probability (a number between 0 and 1) into a simple
action: APPROVE, REVIEW, or BLOCK.

Think of it like a credit card fraud alert:
- LOW probability  -> APPROVE   (let the transaction go through)
- Medium probability -> REVIEW  (flag it for a human to check)
- HIGH probability  -> BLOCK    (stop the transaction)

The boundaries between these zones are configurable thresholds, not hardcoded
magic numbers. This makes it easy to tighten or loosen the fraud rules without
touching the code.
"""

from __future__ import annotations

from dataclasses import dataclass

from common.logging import get_logger

logger = get_logger(__name__)

# Decision labels returned by the engine.
APPROVE = "APPROVE"
REVIEW = "REVIEW"
BLOCK = "BLOCK"

# Risk bands (informational, shown alongside the decision).
LOW = "LOW"
MEDIUM = "MEDIUM"
HIGH = "HIGH"


@dataclass(frozen=True)
class Decision:
    """The result of running the decision engine on one probability."""

    decision: str  # one of APPROVE / REVIEW / BLOCK
    risk_band: str  # one of LOW / MEDIUM / HIGH
    probability: float  # the raw fraud score (0 to 1)
    threshold_review: float  # the review boundary that was used
    threshold_block: float  # the block boundary that was used


class RiskDecisionEngine:
    """Scores a fraud probability and returns APPROVE / REVIEW / BLOCK.

    Parameters
    ----------
    review_probability:
        Probability at or above which a transaction is flagged for review.
        Defaults to 0.40 (40%).
    block_probability:
        Probability at or above which a transaction is blocked.
        Defaults to 0.80 (80%). Must be >= review_probability.
    """

    def __init__(self, review_probability: float = 0.4, block_probability: float = 0.8) -> None:
        # Sanity check: review threshold can't be higher than block threshold,
        # and both must be valid probabilities (between 0 and 1).
        if not (0.0 <= review_probability <= block_probability <= 1.0):
            raise ValueError("Require 0 <= review_probability <= block_probability <= 1")
        self.review_probability = review_probability
        self.block_probability = block_probability
        logger.info(
            "decision_engine_configured",
            extra={"review_probability": review_probability, "block_probability": block_probability},
        )

    def decide(self, probability: float) -> Decision:
        """Convert a fraud probability into a decision.

        Rules:
          - p >= block_probability   -> BLOCK   (HIGH risk)
          - review <= p < block      -> REVIEW  (MEDIUM risk)
          - p < review               -> APPROVE (LOW risk)

        Parameters
        ----------
        probability:
            Fraud score from the model, expected in the range [0, 1].

        Returns
        -------
        Decision:
            A frozen dataclass with the decision, risk band, and thresholds used.
        """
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
