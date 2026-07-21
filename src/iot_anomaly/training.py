"""Training orchestration: fit every model on benign data, score, profile.

Produces normalised validation/test scores and per-model efficiency metrics.
Threshold calibration, ensemble weighting and final evaluation live in
:mod:`experiment` so this module stays focused on fitting and scoring.
"""

from __future__ import annotations

import logging
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import psutil

from .config import Config
from .ensemble import ScoreNormalizer
from .models import build_sklearn_models
from .preprocessing import SplitData

logger = logging.getLogger(__name__)


@dataclass
class TrainingArtifacts:
    """Everything downstream steps need after training."""

    models: dict[str, Any] = field(default_factory=dict)
    normalizers: dict[str, ScoreNormalizer] = field(default_factory=dict)
    val_scores: dict[str, np.ndarray] = field(default_factory=dict)
    test_scores: dict[str, np.ndarray] = field(default_factory=dict)
    efficiency: dict[str, dict] = field(default_factory=dict)
    autoencoder_history: list[dict] = field(default_factory=list)


def _build_all_models(cfg: Config, seed: int) -> dict[str, Any]:
    """Build the ordered set of enabled models (AE/hybrid share one AE)."""
    models: dict[str, Any] = {}
    for m in build_sklearn_models(cfg):
        models[m.name] = m

    ae_model = None
    if cfg.get("models.autoencoder.enable", True):
        from .autoencoder import AutoencoderModel

        ae_cfg = cfg.section("models")["autoencoder"]
        ae_model = AutoencoderModel(
            hidden_dims=list(ae_cfg.get("hidden_dims", [128, 64])),
            bottleneck=int(ae_cfg.get("bottleneck", 16)),
            dropout=float(ae_cfg.get("dropout", 0.0)),
            max_epochs=int(ae_cfg.get("max_epochs", 40)),
            batch_size=int(ae_cfg.get("batch_size", 512)),
            learning_rate=float(ae_cfg.get("learning_rate", 1e-3)),
            weight_decay=float(ae_cfg.get("weight_decay", 0.0)),
            early_stopping_patience=int(ae_cfg.get("early_stopping_patience", 5)),
            seed=seed,
        )
        models["autoencoder"] = ae_model

    if cfg.get("models.hybrid.enable", True):
        from .autoencoder import HybridAEIsolationForest

        h_cfg = cfg.section("models")["hybrid"]
        # Reuse the (to-be-)trained AE object so it is only trained once.
        models["hybrid"] = HybridAEIsolationForest(
            autoencoder=ae_model,
            n_estimators=int(h_cfg.get("n_estimators", 200)),
            contamination=h_cfg.get("contamination", "auto"),
            seed=seed,
        )
    return models


def train_and_score(cfg: Config, data: SplitData) -> TrainingArtifacts:
    """Fit all enabled models on benign training data and score val/test.

    Args:
        cfg: Pipeline configuration.
        data: Preprocessed split data.

    Returns:
        Populated :class:`TrainingArtifacts`.
    """
    seed = int(cfg.get("run.seed", 42))
    models = _build_all_models(cfg, seed)
    art = TrainingArtifacts()

    # Order matters: train the autoencoder before the hybrid that reuses it.
    order = [n for n in ("isolation_forest", "lof", "ocsvm", "autoencoder", "hybrid")
             if n in models]

    for name in order:
        model = models[name]
        proc = psutil.Process()
        tracemalloc.start()
        t0 = time.perf_counter()
        # Hybrid reuses the already-fitted AE (won't retrain it).
        if name == "hybrid" and getattr(model, "autoencoder", None) is not None \
                and getattr(model.autoencoder, "net_", None) is not None:
            model._owns_ae = False
        model.fit(data.X_train_benign)
        train_time = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Reference scores on benign-train -> fit the normaliser (no leakage).
        ref = model.score(data.X_train_benign)
        normalizer = ScoreNormalizer().fit(ref)

        val_raw = model.score(data.X_val)
        t1 = time.perf_counter()
        test_raw = model.score(data.X_test)
        infer_time = time.perf_counter() - t1

        art.models[name] = model
        art.normalizers[name] = normalizer
        art.val_scores[name] = normalizer.transform(val_raw)
        art.test_scores[name] = normalizer.transform(test_raw)
        art.efficiency[name] = {
            "train_time_sec": round(train_time, 4),
            "inference_time_sec": round(infer_time, 4),
            "latency_per_row_ms": round(1000.0 * infer_time / max(len(data.y_test), 1), 6),
            "rows_per_second": round(len(data.y_test) / infer_time, 2) if infer_time > 0 else 0.0,
            "peak_memory_mb": round(peak / (1024 * 1024), 3),
            "rss_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
        }
        logger.info("Trained %s in %.3fs (infer %.3fs)", name, train_time, infer_time)

    if "autoencoder" in art.models:
        art.autoencoder_history = art.models["autoencoder"].history_
    return art
