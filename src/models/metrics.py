"""Evaluation metrics for fraud detection.

Fraud datasets are usually heavily imbalanced (e.g. only ~3.5% of transactions
are fraud). On such data, "accuracy" is misleading: a model that simply guesses
"legitimate" for every transaction would be ~96.5% accurate while catching zero
fraud.

Because of this, we do not report accuracy. Instead we use metrics that are
sensitive to the minority (fraud) class:

- PR-AUC (primary): Area under the precision-recall curve. Best for imbalanced data.
- ROC-AUC: Area under the receiver operating characteristic curve.
- Precision: Of all transactions flagged as fraud, how many actually were?
- Recall: Of all actual fraud, how much did we catch?
- F1: Harmonic mean of precision and recall.
- FPR: False-positive rate (legit transactions we wrongly flagged as fraud).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class EvalResult:
    """Container for all evaluation metrics computed on a test set."""

    pr_auc: float
    roc_auc: float
    precision: float
    recall: float
    f1: float
    fpr: float
    confusion_matrix: list[list[int]]
    threshold: float
    n_samples: int
    n_fraud: int

    def to_dict(self) -> dict:
        """Convert the result to a plain dictionary (useful for JSON export)."""
        return {
            "pr_auc": self.pr_auc,
            "roc_auc": self.roc_auc,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "fpr": self.fpr,
            "confusion_matrix": self.confusion_matrix,
            "threshold": self.threshold,
            "n_samples": self.n_samples,
            "n_fraud": self.n_fraud,
        }


def compute_metrics(y_true, y_prob, threshold: float = 0.4) -> EvalResult:
    """Compute all fraud-relevant metrics for a set of predictions.

    Parameters
    ----------
    y_true:
        Ground-truth labels (0 = legitimate, 1 = fraud).
    y_prob:
        Predicted fraud probabilities from the model (0 to 1).
    threshold:
        Probability cutoff used to turn probabilities into 0/1 predictions.
        Defaults to 0.4.

    Returns
    -------
    EvalResult:
        All computed metrics.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    pr_auc = float(average_precision_score(y_true, y_prob))
    roc_auc = float(roc_auc_score(y_true, y_prob))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    return EvalResult(
        pr_auc=pr_auc,
        roc_auc=roc_auc,
        precision=precision,
        recall=recall,
        f1=f1,
        fpr=fpr,
        confusion_matrix=[[int(tn), int(fp)], [int(fn), int(tp)]],
        threshold=float(threshold),
        n_samples=int(len(y_true)),
        n_fraud=int((y_true == 1).sum()),
    )


def pr_auc_only(y_true, y_prob) -> float:
    """Return only the PR-AUC score (useful for model selection during training)."""
    return float(average_precision_score(np.asarray(y_true).astype(int), np.asarray(y_prob, dtype=float)))