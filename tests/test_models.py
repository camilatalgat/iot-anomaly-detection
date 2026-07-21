"""Tests for model interface, score direction and persistence."""
from __future__ import annotations

import numpy as np
import pytest

from iot_anomaly.models import IsolationForestModel, LOFModel


def _benign_and_mixed():
    rng = np.random.default_rng(0)
    benign = rng.normal(0, 1, size=(300, 4)).astype("float32")
    attack = rng.normal(6, 1, size=(50, 4)).astype("float32")
    mixed = np.vstack([benign, attack]).astype("float32")
    return benign, mixed, np.array([0] * 300 + [1] * 50)


def test_isolation_forest_direction_and_io(tmp_path):
    benign, mixed, y = _benign_and_mixed()
    model = IsolationForestModel(n_estimators=50, random_state=0).fit(benign)
    scores = model.score(mixed)
    assert scores[y == 1].mean() > scores[y == 0].mean()  # higher = more anomalous
    p = tmp_path / "if.joblib"
    model.save(str(p))
    from iot_anomaly.models import BaseAnomalyModel
    reloaded = BaseAnomalyModel.load(str(p))
    assert np.allclose(reloaded.score(mixed), scores)


def test_lof_direction():
    benign, mixed, y = _benign_and_mixed()
    model = LOFModel(n_neighbors=10).fit(benign)
    scores = model.score(mixed)
    assert scores[y == 1].mean() > scores[y == 0].mean()


def test_autoencoder_if_torch_available(tmp_path):
    pytest.importorskip("torch")
    from iot_anomaly.autoencoder import AutoencoderModel
    benign, mixed, y = _benign_and_mixed()
    ae = AutoencoderModel(hidden_dims=[8], bottleneck=3, max_epochs=5,
                          batch_size=32, seed=0).fit(benign)
    scores = ae.score(mixed)
    assert scores[y == 1].mean() > scores[y == 0].mean()
    p = tmp_path / "ae.pt"
    ae.save(str(p))
    reloaded = AutoencoderModel.load(str(p))
    assert np.allclose(reloaded.score(mixed), scores, atol=1e-5)
