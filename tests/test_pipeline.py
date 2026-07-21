"""Integration-ish tests: normalisation, thresholds, ensemble, mini end-to-end."""
from __future__ import annotations

import numpy as np
import pytest

from iot_anomaly.data_cleaner import clean
from iot_anomaly.dataset_adapter import get_adapter
from iot_anomaly.ensemble import (
    ScoreNormalizer, calibrate_threshold, compute_weights, soft_vote,
)
from iot_anomaly.preprocessing import prepare_splits
from iot_anomaly.training import train_and_score
from tests.conftest import minimal_config


def test_score_normalizer_range():
    s = np.array([1.0, 2.0, 3.0, 100.0])
    n = ScoreNormalizer().fit(s)
    out = n.transform(s)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_threshold_methods_run():
    y = np.array([0, 0, 1, 1, 0, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9, 0.15, 0.7])
    for method in ("percentile", "best_f1", "target_fpr"):
        thr = calibrate_threshold(y, s, method)
        assert np.isfinite(thr)


def test_soft_vote_and_weights():
    val = {"a": np.array([0.1, 0.9]), "b": np.array([0.2, 0.8])}
    y = np.array([0, 1])
    w = compute_weights(val, y, "equal", None)
    assert abs(sum(w.values()) - 1.0) < 1e-9
    combined = soft_vote(val, w)
    assert combined.shape == (2,)


def test_mini_end_to_end(toy_frame):
    cfg = minimal_config()
    adapter = get_adapter("ton_iot")
    cleaned, _ = clean(toy_frame, adapter, "label", 0.5, 0.99, keep_timestamp=False)
    data = prepare_splits(cleaned, "robust", (0.6, 0.2, 0.2), 42,
                          cfg.section("feature_selection"), False)
    art = train_and_score(cfg, data)
    assert set(art.models) == {"isolation_forest", "lof"}
    for name in art.models:
        assert art.test_scores[name].shape == data.y_test.shape
        assert 0.0 <= art.test_scores[name].min() <= 1.0


def test_api_health_if_fastapi_available():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from iot_anomaly.api import app
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert "status" in r.json()
