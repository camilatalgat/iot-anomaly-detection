"""Pytest configuration: make the src package importable and provide fixtures."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))


@pytest.fixture
def toy_frame() -> pd.DataFrame:
    """Small real-shaped labelled frame (benign cluster + separated attacks).

    This is a unit-test fixture, not a stand-in for the real dataset used by the
    pipeline. It only exercises code paths in isolation.
    """
    rng = np.random.default_rng(0)
    n_benign, n_attack = 300, 100
    benign = rng.normal(0.0, 1.0, size=(n_benign, 5))
    attack = rng.normal(6.0, 1.5, size=(n_attack, 5))
    X = np.vstack([benign, attack]).astype("float32")
    y = np.array([0] * n_benign + [1] * n_attack)
    df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(5)])
    df["proto"] = rng.choice(["tcp", "udp"], size=len(df))  # categorical
    df["label"] = y
    return df.sample(frac=1.0, random_state=1).reset_index(drop=True)


def minimal_config() -> "object":
    """Return an in-memory Config enabling only fast, torch-free models."""
    from iot_anomaly.config import Config

    data = {
        "dataset": {"name": "ton_iot", "raw_dir": "data/raw/ton_iot",
                    "processed_dir": "data/processed/ton_iot",
                    "processed_file": "data/processed/ton_iot/ton_iot_cleaned.parquet"},
        "output": {"base_dir": "outputs", "models_dir": "models"},
        "run": {"seed": 42, "max_rows": 1000, "chunk_size": 500, "n_workers": 1},
        "split": {"train_ratio": 0.6, "val_ratio": 0.2, "test_ratio": 0.2,
                  "temporal": False},
        "cleaning": {"missing_value_threshold": 0.5, "near_constant_threshold": 0.99},
        "feature_selection": {"enable": True, "variance_threshold": 0.0,
                              "correlation_threshold": 0.95},
        "preprocessing": {"scaler": "robust"},
        "models": {
            "isolation_forest": {"enable": True, "n_estimators": 50,
                                 "max_samples": "auto", "max_features": 1.0,
                                 "contamination": "auto"},
            "lof": {"enable": True, "n_neighbors": 10, "metric": "minkowski",
                    "contamination": "auto", "max_train_samples": 1000},
            "ocsvm": {"enable": False},
            "autoencoder": {"enable": False},
            "hybrid": {"enable": False},
        },
        "ensemble": {"members": ["isolation_forest", "lof"], "weight_mode": "equal",
                     "manual_weights": {}},
        "threshold": {"method": "best_f1", "percentile": 95, "target_fpr": 0.05},
        "logging": {"level": "INFO", "dir": "outputs/logs"},
    }
    return Config(data)
