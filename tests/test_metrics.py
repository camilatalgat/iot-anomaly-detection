"""Tests for evaluation metrics."""
from __future__ import annotations

import numpy as np

from iot_anomaly.evaluation import compute_metrics


def test_metrics_perfect_separation():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.9, 0.8])
    pred = np.array([0, 0, 1, 1])
    m = compute_metrics(y, scores, pred)
    assert m["f1"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}


def test_metrics_single_class_safe():
    y = np.array([0, 0, 0])
    scores = np.array([0.1, 0.2, 0.3])
    pred = np.array([0, 0, 0])
    m = compute_metrics(y, scores, pred)
    assert np.isnan(m["roc_auc"])  # undefined with one class -> NaN, no crash
    assert m["accuracy"] == 1.0
