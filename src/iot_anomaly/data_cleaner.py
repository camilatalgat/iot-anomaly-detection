"""Cleaning pipeline for real TON_IoT network-flow data.

Row/column cleaning, label mapping and leakage prevention happen here and are
dataset-agnostic beyond the adapter. Scaling, encoding and feature selection are
deliberately deferred to :mod:`preprocessing` so they can be fit on the training
split only (no leakage). A structured cleaning report is produced for the record.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .dataset_adapter import DatasetAdapter

logger = logging.getLogger(__name__)

TS_SORT_COL = "_ts_sort"  # internal timestamp sort key (not a feature)
LABEL_COL = "label"       # normalised binary label column (0=normal, 1=attack)


@dataclass
class CleaningReport:
    """Structured record of what the cleaner did."""

    source_files: list[str] = field(default_factory=list)
    original_rows: int = 0
    final_rows: int = 0
    original_features: int = 0
    final_features: int = 0
    duplicate_rows_removed: int = 0
    missing_before: int = 0
    missing_after: int = 0
    removed_columns: list[str] = field(default_factory=list)
    selected_columns: list[str] = field(default_factory=list)
    numerical_columns: list[str] = field(default_factory=list)
    categorical_columns: list[str] = field(default_factory=list)
    label_distribution: dict[str, int] = field(default_factory=dict)
    benign_count: int = 0
    attack_count: int = 0
    memory_before_mb: float = 0.0
    memory_after_mb: float = 0.0
    processing_time_sec: float = 0.0
    processed_output_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dict."""
        return self.__dict__.copy()


def _mem_mb(df: pd.DataFrame) -> float:
    """Return the DataFrame's memory usage in MB."""
    return float(df.memory_usage(deep=True).sum() / (1024 * 1024))


def map_labels(series: pd.Series, normal_values: tuple[str, ...]) -> np.ndarray:
    """Map raw labels to binary (0 = normal, 1 = attack).

    Comparison is done on lower-cased, stripped strings so numeric (0/1) and
    textual (normal/backdoor) labels both work.

    Raises:
        ValueError: If the mapping collapses to a single class.
    """
    normal_set = {str(v).strip().lower() for v in normal_values}
    as_str = series.astype(str).str.strip().str.lower()
    y = (~as_str.isin(normal_set)).astype(int).to_numpy()
    if y.min() == y.max():
        raise ValueError(
            "Label mapping produced a single class. Check the adapter's "
            f"normal_values against observed labels: "
            f"{sorted(series.astype(str).unique())[:20]}"
        )
    return y


def clean(
    df: pd.DataFrame,
    adapter: DatasetAdapter,
    label_column: str | None,
    missing_value_threshold: float,
    near_constant_threshold: float,
    keep_timestamp: bool,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Run the full cleaning pipeline and return (clean_frame, report).

    Args:
        df: Raw loaded frame.
        adapter: Dataset adapter for identifier/leakage/label discovery.
        label_column: Resolved label column, or None to auto-detect here.
        missing_value_threshold: Drop columns with more than this missing fraction.
        near_constant_threshold: Drop columns whose top value exceeds this frequency.
        keep_timestamp: If True, keep a parsed timestamp sort key for temporal split.

    Returns:
        Tuple of (cleaned DataFrame with binary ``label`` column, report).

    Raises:
        ValueError: If no label column can be resolved.
    """
    t0 = time.perf_counter()
    report = CleaningReport()
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    report.original_rows = len(df)
    report.original_features = df.shape[1]
    report.memory_before_mb = round(_mem_mb(df), 3)
    report.missing_before = int(df.isna().sum().sum())

    # Normalise column names to snake_case-ish lowercase.
    rename = {c: c.strip().lower().replace(" ", "_") for c in df.columns}
    df = df.rename(columns=rename)

    label_column = (label_column or "").strip().lower() or \
        adapter.resolve_label_column(list(df.columns))
    if not label_column or label_column not in df.columns:
        raise ValueError(
            "Could not resolve a label column. Available columns: "
            f"{list(df.columns)}"
        )

    # Optional timestamp sort key for temporal splitting.
    ts_present = adapter.resolve_present(list(df.columns), adapter.timestamp_candidates)
    if keep_timestamp and ts_present:
        ts_col = ts_present[0]
        parsed = pd.to_datetime(df[ts_col], errors="coerce", utc=True)
        if parsed.notna().mean() > 0.5:
            df[TS_SORT_COL] = parsed.astype("int64", copy=False)

    # Map labels -> binary, then set aside.
    y = map_labels(df[label_column], adapter.normal_values)

    # Remove label, identifiers, timestamps and leakage columns from features.
    leak_cols = set()
    leak_cols.add(label_column)
    leak_cols.update(adapter.resolve_present(list(df.columns), adapter.identifier_candidates))
    leak_cols.update(adapter.resolve_present(list(df.columns), adapter.timestamp_candidates))
    leak_cols.update(adapter.resolve_present(list(df.columns), adapter.extra_leakage_candidates))
    leak_cols.update(adapter.resolve_present(list(df.columns), adapter.drop_columns))
    removed: list[str] = []
    feature_df = df.drop(columns=[c for c in leak_cols if c in df.columns], errors="ignore")
    removed.extend(sorted(leak_cols & set(df.columns)))

    # Coerce object columns that are actually numeric; replace inf.
    feature_df = feature_df.replace([np.inf, -np.inf], np.nan)
    for col in feature_df.columns:
        if feature_df[col].dtype == object:
            coerced = pd.to_numeric(feature_df[col], errors="coerce")
            # If most values convert cleanly, treat as numeric.
            if coerced.notna().mean() >= 0.9:
                feature_df[col] = coerced

    # Drop fully empty rows/columns and exact duplicate columns.
    before_rows = len(feature_df)
    keep_mask = ~feature_df.isna().all(axis=1)
    feature_df = feature_df[keep_mask]
    y = y[keep_mask.to_numpy()]
    ts_key = df.loc[keep_mask, TS_SORT_COL] if TS_SORT_COL in df.columns else None

    all_nan_cols = [c for c in feature_df.columns if feature_df[c].isna().all()]
    feature_df = feature_df.drop(columns=all_nan_cols)
    removed.extend(all_nan_cols)

    # Columns exceeding the missing-value threshold.
    frac_missing = feature_df.isna().mean()
    high_missing = frac_missing[frac_missing > missing_value_threshold].index.tolist()
    feature_df = feature_df.drop(columns=high_missing)
    removed.extend(high_missing)

    # Constant and near-constant columns.
    const_cols, near_const = [], []
    for col in feature_df.columns:
        nunique = feature_df[col].nunique(dropna=True)
        if nunique <= 1:
            const_cols.append(col)
            continue
        top_freq = feature_df[col].value_counts(normalize=True, dropna=True)
        if len(top_freq) and top_freq.iloc[0] > near_constant_threshold:
            near_const.append(col)
    drop_low_var = const_cols + near_const
    feature_df = feature_df.drop(columns=drop_low_var)
    removed.extend(drop_low_var)

    # Impute: median (numeric) / most-frequent-or-'unknown' (categorical).
    numeric_cols = feature_df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in feature_df.columns if c not in numeric_cols]
    for col in numeric_cols:
        if feature_df[col].isna().any():
            feature_df[col] = feature_df[col].fillna(feature_df[col].median())
    for col in categorical_cols:
        if feature_df[col].isna().any():
            mode = feature_df[col].mode(dropna=True)
            fill = mode.iloc[0] if len(mode) else "unknown"
            feature_df[col] = feature_df[col].fillna(fill).astype(str)
        else:
            feature_df[col] = feature_df[col].astype(str)

    # Reattach label (+ optional timestamp key) and drop duplicate rows.
    feature_df = feature_df.reset_index(drop=True)
    feature_df[LABEL_COL] = y
    if ts_key is not None:
        feature_df[TS_SORT_COL] = ts_key.reset_index(drop=True)

    before_dedup = len(feature_df)
    feature_df = feature_df.drop_duplicates().reset_index(drop=True)
    report.duplicate_rows_removed = before_dedup - len(feature_df)

    # Downcast floats to float32.
    for col in feature_df.select_dtypes(include=["float64"]).columns:
        feature_df[col] = feature_df[col].astype(np.float32)

    # Finalise report.
    y_final = feature_df[LABEL_COL].to_numpy()
    report.final_rows = len(feature_df)
    feat_only = [c for c in feature_df.columns if c not in (LABEL_COL, TS_SORT_COL)]
    report.final_features = len(feat_only)
    report.removed_columns = sorted(set(removed))
    report.selected_columns = feat_only
    report.numerical_columns = [c for c in numeric_cols if c in feat_only]
    report.categorical_columns = [c for c in categorical_cols if c in feat_only]
    report.missing_after = int(feature_df[feat_only].isna().sum().sum())
    report.benign_count = int((y_final == 0).sum())
    report.attack_count = int((y_final == 1).sum())
    report.label_distribution = {"normal": report.benign_count, "attack": report.attack_count}
    report.memory_after_mb = round(_mem_mb(feature_df), 3)
    report.processing_time_sec = round(time.perf_counter() - t0, 4)

    logger.info(
        "Cleaning done: %d->%d rows, %d->%d features, dups removed=%d, "
        "normal=%d attack=%d",
        report.original_rows, report.final_rows,
        report.original_features, report.final_features,
        report.duplicate_rows_removed, report.benign_count, report.attack_count,
    )
    return feature_df, report
