"""Unit tests for the risk decision engine."""

import pytest

from decisioning.engine import RiskDecisionEngine, APPROVE, REVIEW, BLOCK


def test_threshold_bands():
    engine = RiskDecisionEngine(review_probability=0.4, block_probability=0.8)
    assert engine.decide(0.1).decision == APPROVE
    assert engine.decide(0.1).risk_band == "LOW"
    assert engine.decide(0.5).decision == REVIEW
    assert engine.decide(0.5).risk_band == "MEDIUM"
    assert engine.decide(0.9).decision == BLOCK
    assert engine.decide(0.9).risk_band == "HIGH"


def test_boundaries():
    engine = RiskDecisionEngine(review_probability=0.4, block_probability=0.8)
    assert engine.decide(0.4).decision == REVIEW     # >= review -> REVIEW
    assert engine.decide(0.8).decision == BLOCK      # >= block -> BLOCK


def test_invalid_probability_rejected():
    engine = RiskDecisionEngine()
    with pytest.raises(ValueError):
        engine.decide(-0.1)
    with pytest.raises(ValueError):
        engine.decide(1.1)


def test_invalid_configuration_rejected():
    with pytest.raises(ValueError):
        RiskDecisionEngine(review_probability=0.8, block_probability=0.4)
