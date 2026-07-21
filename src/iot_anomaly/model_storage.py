"""Persistence for models, preprocessing objects and metadata, plus a Predictor.

The :class:`Predictor` reloads the exact preprocessing + models + ensemble
weights + threshold used at training time, so the API produces identical scoring
without retraining.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .ensemble import ScoreNormalizer, soft_vote

logger = logging.getLogger(__name__)


def _model_filename(name: str) -> str:
    """Return the on-disk filename for a model by type."""
    if name == "autoencoder":
        return f"{name}.pt"
    return f"{name}.joblib"


def save_deployment(
    models_dir: str | Path,
    preprocessor: Any,
    selector: Any,
    feature_names: list[str],
    models: dict[str, Any],
    normalizers: dict[str, ScoreNormalizer],
    weights: dict[str, float],
    threshold: float,
    adapter_name: str,
    per_model_metadata: dict[str, dict],
) -> dict[str, str]:
    """Persist the full deployment bundle and return the written paths.

    Args:
        models_dir: Base ``models/`` directory.
        preprocessor: Fitted ColumnTransformer.
        selector: Fitted FeatureSelector.
        feature_names: Final selected feature names.
        models: Mapping model-name -> fitted model object.
        normalizers: Mapping model-name -> fitted ScoreNormalizer.
        weights: Ensemble weights.
        threshold: Decision threshold (on ensemble score).
        adapter_name: Dataset adapter name.
        per_model_metadata: Extra metadata per model (metrics, hyperparams...).

    Returns:
        Dict of written artefact paths.
    """
    base = Path(models_dir)
    (base / "trained").mkdir(parents=True, exist_ok=True)
    (base / "preprocessors").mkdir(parents=True, exist_ok=True)
    (base / "metadata").mkdir(parents=True, exist_ok=True)

    pre_path = base / "preprocessors" / "preprocessor.joblib"
    joblib.dump({"preprocessor": preprocessor, "selector": selector,
                 "feature_names": feature_names,
                 "input_columns": list(getattr(preprocessor, "feature_names_in_", []))},
                pre_path)
    norm_path = base / "preprocessors" / "normalizers.joblib"
    joblib.dump(normalizers, norm_path)

    model_files: dict[str, str] = {}
    for name, model in models.items():
        mpath = base / "trained" / _model_filename(name)
        model.save(str(mpath))
        model_files[name] = str(mpath)
        meta = {
            "model_type": name,
            "training_date": datetime.now(timezone.utc).isoformat(),
            "dataset": adapter_name,
            "selected_features": feature_names,
            "threshold": threshold,
            "preprocessing_file": str(pre_path),
            **per_model_metadata.get(name, {}),
        }
        with (base / "metadata" / f"{name}.json").open("w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)

    deployment = {
        "adapter": adapter_name,
        "feature_names": feature_names,
        "input_columns": list(getattr(preprocessor, "feature_names_in_", [])),
        "model_files": model_files,
        "preprocessor_file": str(pre_path),
        "normalizers_file": str(norm_path),
        "weights": weights,
        "threshold": threshold,
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    dep_path = base / "metadata" / "deployment.json"
    with dep_path.open("w", encoding="utf-8") as fh:
        json.dump(deployment, fh, indent=2)
    logger.info("Saved deployment bundle under %s", base)
    return {"deployment": str(dep_path), "preprocessor": str(pre_path), **model_files}


def _load_model(name: str, path: str) -> Any:
    """Load a single model by type."""
    if name == "autoencoder":
        from .autoencoder import AutoencoderModel

        return AutoencoderModel.load(path)
    if name == "hybrid":
        from .autoencoder import HybridAEIsolationForest

        return HybridAEIsolationForest.load(path)
    from .models import BaseAnomalyModel

    return BaseAnomalyModel.load(path)


class Predictor:
    """Reload a deployment bundle and score new records identically to training."""

    def __init__(self, models_dir: str | Path) -> None:
        base = Path(models_dir)
        dep_path = base / "metadata" / "deployment.json"
        if not dep_path.is_file():
            raise FileNotFoundError(
                f"No deployment bundle at {dep_path}. Train the pipeline first."
            )
        self.deployment = json.loads(dep_path.read_text(encoding="utf-8"))
        pre = joblib.load(self.deployment["preprocessor_file"])
        self.preprocessor = pre["preprocessor"]
        self.selector = pre["selector"]
        self.feature_names = pre["feature_names"]
        self.input_columns = self.deployment["input_columns"]
        self.normalizers = joblib.load(self.deployment["normalizers_file"])
        self.weights = self.deployment["weights"]
        self.threshold = float(self.deployment["threshold"])
        self.models = {n: _load_model(n, p)
                       for n, p in self.deployment["model_files"].items()}
        # Reuse the standalone autoencoder inside the hybrid when both are present.
        if "hybrid" in self.models and "autoencoder" in self.models:
            self.models["hybrid"].autoencoder = self.models["autoencoder"]

    def _align(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalise names and align columns to the training input schema."""
        df = df.copy()
        df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
        for col in self.input_columns:
            if col not in df.columns:
                df[col] = 0  # neutral fill; scaler/encoder handle it
        return df[self.input_columns]

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a DataFrame with ensemble scores and predictions for ``df``."""
        aligned = self._align(df)
        Xt = self.preprocessor.transform(aligned).astype(np.float32)
        Xt = pd.DataFrame(Xt, columns=self.preprocessor.get_feature_names_out())
        Xt = self.selector.transform(Xt)

        norm_scores: dict[str, np.ndarray] = {}
        for name, model in self.models.items():
            raw = model.score(Xt)
            norm_scores[name] = self.normalizers[name].transform(raw)
        ensemble = soft_vote(norm_scores, self.weights)
        preds = (ensemble >= self.threshold).astype(int)
        out = pd.DataFrame({"ensemble_score": ensemble, "prediction": preds})
        for name, s in norm_scores.items():
            out[f"score_{name}"] = s
        return out
