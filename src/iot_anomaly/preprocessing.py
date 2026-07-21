"""Splitting and preprocessing (scaling, one-hot encoding, feature selection).

Guarantees:
    * train / validation / test split happens *before* any transformer is fit;
    * scaler and one-hot encoder are fit on the **training split only**;
    * feature selection is fit on the training matrix only;
    * the label is never part of the feature matrix.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from .data_cleaner import LABEL_COL, TS_SORT_COL
from .feature_selection import FeatureSelector

logger = logging.getLogger(__name__)


@dataclass
class SplitData:
    """Preprocessed, split matrices ready for the models."""

    X_train: pd.DataFrame          # full training split (features)
    X_train_benign: pd.DataFrame   # benign-only training rows (for fitting)
    y_train: np.ndarray
    X_val: pd.DataFrame
    y_val: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    feature_names: list[str]
    preprocessor: Any              # fitted ColumnTransformer
    selector: FeatureSelector
    class_counts: dict[str, int]


def _split_indices(
    n: int, y: np.ndarray, ratios: tuple[float, float, float],
    seed: int, ts_key: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return train/val/test index arrays (temporal if ``ts_key`` given)."""
    tr, va, _ = ratios
    if ts_key is not None:
        order = np.argsort(ts_key, kind="stable")
        n_tr = int(n * tr)
        n_va = int(n * va)
        return order[:n_tr], order[n_tr:n_tr + n_va], order[n_tr + n_va:]
    from sklearn.model_selection import train_test_split

    idx = np.arange(n)
    idx_tr, idx_tmp, y_tr, y_tmp = train_test_split(
        idx, y, train_size=tr, random_state=seed, stratify=y
    )
    rel_val = va / (1.0 - tr)
    idx_va, idx_te = train_test_split(
        idx_tmp, train_size=rel_val, random_state=seed, stratify=y_tmp
    )
    return idx_tr, idx_va, idx_te


def build_preprocessor(
    numeric_cols: list[str], categorical_cols: list[str], scaler: str
) -> ColumnTransformer:
    """Build the impute-free scaler + one-hot ColumnTransformer.

    Imputation already happened in the cleaner, so this only scales numeric and
    one-hot-encodes categorical columns.
    """
    scaler_obj = RobustScaler() if scaler == "robust" else StandardScaler()
    transformers = []
    if numeric_cols:
        transformers.append(("num", scaler_obj, numeric_cols))
    if categorical_cols:
        transformers.append((
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_cols,
        ))
    return ColumnTransformer(transformers, remainder="drop")


def prepare_splits(
    df: pd.DataFrame,
    scaler: str,
    ratios: tuple[float, float, float],
    seed: int,
    feature_selection: dict,
    temporal: bool,
) -> SplitData:
    """Split then preprocess a cleaned frame without leakage.

    Args:
        df: Cleaned frame containing feature columns plus ``label``.
        scaler: 'robust' or 'standard'.
        ratios: (train, val, test) fractions summing to 1.
        seed: Random seed.
        feature_selection: Dict with keys enable/variance_threshold/correlation_threshold.
        temporal: Use a temporal split when a timestamp key is present.

    Returns:
        A populated :class:`SplitData`.
    """
    if LABEL_COL not in df.columns:
        raise ValueError(f"Cleaned frame must contain a '{LABEL_COL}' column.")

    y = df[LABEL_COL].to_numpy().astype(int)
    ts_key = None
    if temporal and TS_SORT_COL in df.columns:
        ts_key = df[TS_SORT_COL].to_numpy()
    X_all = df.drop(columns=[c for c in (LABEL_COL, TS_SORT_COL) if c in df.columns])

    numeric_cols = X_all.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in X_all.columns if c not in numeric_cols]

    idx_tr, idx_va, idx_te = _split_indices(len(X_all), y, ratios, seed, ts_key)
    X_tr_raw, X_va_raw, X_te_raw = X_all.iloc[idx_tr], X_all.iloc[idx_va], X_all.iloc[idx_te]
    y_tr, y_va, y_te = y[idx_tr], y[idx_va], y[idx_te]

    # Fit preprocessing on the TRAINING split only.
    pre = build_preprocessor(numeric_cols, categorical_cols, scaler)
    pre.fit(X_tr_raw)
    names = list(pre.get_feature_names_out())

    def _tf(frame: pd.DataFrame) -> pd.DataFrame:
        arr = pre.transform(frame).astype(np.float32)
        return pd.DataFrame(arr, columns=names, index=frame.index)

    X_tr = _tf(X_tr_raw)
    X_va = _tf(X_va_raw)
    X_te = _tf(X_te_raw)

    # Feature selection fit on training features only.
    selector = FeatureSelector(
        variance_threshold=float(feature_selection.get("variance_threshold", 0.0)),
        correlation_threshold=float(feature_selection.get("correlation_threshold", 0.95)),
    )
    if feature_selection.get("enable", True):
        selector.fit(X_tr)
    else:
        selector.selected_ = names
    X_tr, X_va, X_te = selector.transform(X_tr), selector.transform(X_va), selector.transform(X_te)

    benign_mask = y_tr == 0
    if benign_mask.sum() < 10:
        raise ValueError("Too few benign training rows to fit unsupervised models.")

    counts = {
        "train_total": int(len(y_tr)),
        "train_benign": int(benign_mask.sum()),
        "train_attack": int((y_tr == 1).sum()),
        "val_benign": int((y_va == 0).sum()),
        "val_attack": int((y_va == 1).sum()),
        "test_benign": int((y_te == 0).sum()),
        "test_attack": int((y_te == 1).sum()),
    }
    logger.info("Split -> train=%d val=%d test=%d; features=%d",
                len(y_tr), len(y_va), len(y_te), len(selector.selected_))
    return SplitData(
        X_train=X_tr,
        X_train_benign=X_tr[benign_mask],
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        X_test=X_te,
        y_test=y_te,
        feature_names=selector.selected_,
        preprocessor=pre,
        selector=selector,
        class_counts=counts,
    )
