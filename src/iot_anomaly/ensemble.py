"""Score normalisation, weighted soft-voting ensemble and threshold calibration.

Thresholds and ensemble weights are always chosen on the **validation** split;
the test set is never used for either. Every model's scores are normalised to a
common [0, 1] range before combination so incompatible raw scales are not mixed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, f1_score

logger = logging.getLogger(__name__)


@dataclass
class ScoreNormalizer:
    """Robust min-max normaliser using clipped quantiles.

    Fit on a reference (benign training) score vector, then applied to any split.
    """

    q_low: float = 0.01
    q_high: float = 0.99
    lo_: float = 0.0
    hi_: float = 1.0

    def fit(self, scores: np.ndarray) -> "ScoreNormalizer":
        self.lo_ = float(np.quantile(scores, self.q_low))
        self.hi_ = float(np.quantile(scores, self.q_high))
        if self.hi_ <= self.lo_:
            self.lo_, self.hi_ = float(np.min(scores)), float(np.max(scores))
        if self.hi_ <= self.lo_:
            self.hi_ = self.lo_ + 1e-9
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        clipped = np.clip(scores, self.lo_, self.hi_)
        return (clipped - self.lo_) / (self.hi_ - self.lo_)


def compute_weights(
    val_scores: dict[str, np.ndarray], y_val: np.ndarray,
    mode: str, manual: dict[str, float] | None,
) -> dict[str, float]:
    """Return normalised ensemble weights (sum to 1).

    Args:
        val_scores: Normalised validation scores per model.
        y_val: Validation ground truth.
        mode: 'equal', 'manual' or 'validation' (PR-AUC-proportional).
        manual: Weights used when ``mode == 'manual'``.
    """
    names = list(val_scores.keys())
    if mode == "manual" and manual:
        raw = {n: float(manual.get(n, 0.0)) for n in names}
    elif mode == "validation":
        raw = {n: max(average_precision_score(y_val, val_scores[n]), 1e-3)
               for n in names}
    else:  # equal
        raw = {n: 1.0 for n in names}
    total = sum(raw.values()) or 1.0
    weights = {n: raw[n] / total for n in names}
    logger.info("Ensemble weights (%s): %s", mode,
                {k: round(v, 3) for k, v in weights.items()})
    return weights


def soft_vote(scores: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    """Weighted average of per-model normalised scores."""
    total_w = sum(weights.get(n, 0.0) for n in scores) or 1.0
    out = np.zeros(len(next(iter(scores.values()))), dtype=float)
    for name, s in scores.items():
        out += weights.get(name, 0.0) * s
    return out / total_w


def calibrate_threshold(
    y_val: np.ndarray, scores_val: np.ndarray, method: str,
    percentile: float = 95.0, target_fpr: float = 0.05,
) -> float:
    """Choose a decision threshold on the validation split.

    Args:
        y_val: Validation ground truth (0/1).
        scores_val: Validation anomaly scores.
        method: 'percentile', 'best_f1' or 'target_fpr'.
        percentile: Percentile of benign scores (method='percentile').
        target_fpr: Desired false-positive rate (method='target_fpr').

    Returns:
        The chosen threshold.
    """
    if method == "percentile":
        benign = scores_val[y_val == 0]
        ref = benign if len(benign) else scores_val
        return float(np.percentile(ref, percentile))

    if method == "target_fpr":
        benign = scores_val[y_val == 0]
        ref = benign if len(benign) else scores_val
        return float(np.quantile(ref, 1.0 - target_fpr))

    # best_f1: sweep candidate thresholds and maximise validation F1.
    lo, hi = float(scores_val.min()), float(scores_val.max())
    best_thr, best_f1 = lo, -1.0
    for thr in np.linspace(lo, hi, 200):
        pred = (scores_val >= thr).astype(int)
        f1 = f1_score(y_val, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thr = f1, float(thr)
    return best_thr
