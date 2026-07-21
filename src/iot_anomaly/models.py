"""Classical anomaly detectors with a uniform interface.

Every model implements ``fit(X_benign)``, ``score(X) -> higher = more
anomalous``, ``save(path)`` and ``load(path)``. Consistent score direction is
what lets the ensemble combine them safely.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

logger = logging.getLogger(__name__)


def _as_array(X) -> np.ndarray:
    """Return a float32 numpy view of a DataFrame or array."""
    if isinstance(X, pd.DataFrame):
        return X.to_numpy(dtype=np.float32)
    return np.asarray(X, dtype=np.float32)


class BaseAnomalyModel(ABC):
    """Abstract anomaly detector (higher score = more anomalous)."""

    name: str = "base"

    @abstractmethod
    def fit(self, X_benign) -> "BaseAnomalyModel":
        """Fit on benign observations only."""

    @abstractmethod
    def score(self, X) -> np.ndarray:
        """Return anomaly scores (higher = more anomalous)."""

    def save(self, path: str) -> None:
        """Persist the fitted model with joblib."""
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "BaseAnomalyModel":
        """Load a model previously saved with :meth:`save`."""
        return joblib.load(path)


class IsolationForestModel(BaseAnomalyModel):
    """Isolation Forest detector."""

    name = "isolation_forest"

    def __init__(self, n_estimators: int = 200, max_samples="auto",
                 max_features: float = 1.0, contamination="auto",
                 random_state: int = 42, n_jobs: int = 1) -> None:
        self.model = IsolationForest(
            n_estimators=n_estimators, max_samples=max_samples,
            max_features=max_features, contamination=contamination,
            random_state=random_state, n_jobs=n_jobs,
        )

    def fit(self, X_benign) -> "IsolationForestModel":
        self.model.fit(_as_array(X_benign))
        return self

    def score(self, X) -> np.ndarray:
        # score_samples: higher = more normal -> negate.
        return -self.model.score_samples(_as_array(X))


class LOFModel(BaseAnomalyModel):
    """Local Outlier Factor in novelty mode (fit on benign, score new data)."""

    name = "lof"

    def __init__(self, n_neighbors: int = 20, metric: str = "minkowski",
                 contamination="auto", max_train_samples: int = 50000,
                 random_state: int = 42) -> None:
        self.model = LocalOutlierFactor(
            n_neighbors=n_neighbors, metric=metric,
            contamination=contamination, novelty=True,
        )
        self.max_train_samples = max_train_samples
        self.random_state = random_state
        self.subsampled_ = 0

    def fit(self, X_benign) -> "LOFModel":
        arr = _as_array(X_benign)
        if self.max_train_samples and len(arr) > self.max_train_samples:
            rng = np.random.default_rng(self.random_state)
            idx = rng.choice(len(arr), size=self.max_train_samples, replace=False)
            arr = arr[np.sort(idx)]
            self.subsampled_ = len(arr)
            logger.info("LOF: subsampled benign train to %d rows.", len(arr))
        self.model.fit(arr)
        return self

    def score(self, X) -> np.ndarray:
        return -self.model.score_samples(_as_array(X))


class OCSVMModel(BaseAnomalyModel):
    """One-Class SVM (optional; can be slow, so training is subsampled)."""

    name = "ocsvm"

    def __init__(self, kernel: str = "rbf", gamma="scale", nu: float = 0.05,
                 max_train_samples: int = 20000, random_state: int = 42) -> None:
        self.model = OneClassSVM(kernel=kernel, gamma=gamma, nu=nu)
        self.max_train_samples = max_train_samples
        self.random_state = random_state
        self.subsampled_ = 0

    def fit(self, X_benign) -> "OCSVMModel":
        arr = _as_array(X_benign)
        if self.max_train_samples and len(arr) > self.max_train_samples:
            rng = np.random.default_rng(self.random_state)
            idx = rng.choice(len(arr), size=self.max_train_samples, replace=False)
            arr = arr[np.sort(idx)]
            self.subsampled_ = len(arr)
            logger.warning("OCSVM: subsampled benign train to %d rows.", len(arr))
        self.model.fit(arr)
        return self

    def score(self, X) -> np.ndarray:
        # decision_function: higher = more normal -> negate.
        return -self.model.decision_function(_as_array(X))


def build_sklearn_models(cfg) -> list[BaseAnomalyModel]:
    """Instantiate the enabled classical models from config.

    Args:
        cfg: A :class:`~src.iot_anomaly.config.Config`.

    Returns:
        List of unfitted detectors (Isolation Forest, LOF, optional OCSVM).
    """
    seed = int(cfg.get("run.seed", 42))
    n_jobs = int(cfg.get("run.n_workers", 1))
    models: list[BaseAnomalyModel] = []

    if cfg.get("models.isolation_forest.enable", True):
        m = cfg.section("models")["isolation_forest"]
        models.append(IsolationForestModel(
            n_estimators=int(m.get("n_estimators", 200)),
            max_samples=m.get("max_samples", "auto"),
            max_features=float(m.get("max_features", 1.0)),
            contamination=m.get("contamination", "auto"),
            random_state=seed, n_jobs=n_jobs,
        ))
    if cfg.get("models.lof.enable", True):
        m = cfg.section("models")["lof"]
        models.append(LOFModel(
            n_neighbors=int(m.get("n_neighbors", 20)),
            metric=str(m.get("metric", "minkowski")),
            contamination=m.get("contamination", "auto"),
            max_train_samples=int(m.get("max_train_samples", 50000)),
            random_state=seed,
        ))
    if cfg.get("models.ocsvm.enable", False):
        m = cfg.section("models")["ocsvm"]
        models.append(OCSVMModel(
            kernel=str(m.get("kernel", "rbf")),
            gamma=m.get("gamma", "scale"),
            nu=float(m.get("nu", 0.05)),
            max_train_samples=int(m.get("max_train_samples", 20000)),
            random_state=seed,
        ))
    return models
