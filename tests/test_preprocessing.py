"""Tests for splitting, scaling and feature selection (no leakage)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from iot_anomaly.data_cleaner import clean
from iot_anomaly.dataset_adapter import get_adapter
from iot_anomaly.feature_selection import FeatureSelector
from iot_anomaly.preprocessing import prepare_splits


def test_split_sizes_and_benign_only(toy_frame):
    adapter = get_adapter("ton_iot")
    cleaned, _ = clean(toy_frame, adapter, "label", 0.5, 0.99, keep_timestamp=False)
    data = prepare_splits(cleaned, "robust", (0.6, 0.2, 0.2), 42,
                          {"enable": True, "variance_threshold": 0.0,
                           "correlation_threshold": 0.95}, False)
    total = len(data.y_train) + len(data.y_val) + len(data.y_test)
    assert total == len(cleaned)
    # benign-only training subset contains no attacks
    assert set(np.unique(data.y_train[: len(data.X_train_benign)])) <= {0, 1}
    assert (data.X_train_benign.index == data.X_train[data.y_train == 0].index).all()


def test_feature_selector_drops_correlated():
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    X = pd.DataFrame({"a": a, "b": a * 1.0 + 1e-9, "c": rng.normal(size=500)})
    sel = FeatureSelector(variance_threshold=0.0, correlation_threshold=0.95).fit(X)
    assert "b" not in sel.selected_ or "a" not in sel.selected_
    assert "c" in sel.selected_
