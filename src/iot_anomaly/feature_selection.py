"""Feature selection: variance and correlation filtering.

All decisions are made on the *training* matrix only and then applied to
validation/test, so no information leaks from held-out data.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class FeatureSelector:
    """Variance + correlation feature filter fitted on training data.

    Attributes:
        variance_threshold: Features with variance <= this are dropped.
        correlation_threshold: For any pair correlated above this, one is dropped.
        selected_: Feature names kept after fitting.
        dropped_low_variance_: Names dropped by the variance filter.
        dropped_correlated_: Names dropped by the correlation filter.
    """

    variance_threshold: float = 0.0
    correlation_threshold: float = 0.95
    selected_: list[str] = field(default_factory=list)
    dropped_low_variance_: list[str] = field(default_factory=list)
    dropped_correlated_: list[str] = field(default_factory=list)

    def fit(self, X: pd.DataFrame) -> "FeatureSelector":
        """Fit the selector on the training feature matrix.

        Args:
            X: Numeric training features (already scaled/encoded).

        Returns:
            The fitted selector.
        """
        cols = list(X.columns)

        # Variance filter.
        variances = X.var(axis=0, ddof=0)
        low_var = variances[variances <= self.variance_threshold].index.tolist()
        self.dropped_low_variance_ = low_var
        remaining = [c for c in cols if c not in low_var]

        # Correlation filter on the remaining columns.
        dropped_corr: list[str] = []
        if len(remaining) > 1:
            corr = X[remaining].corr().abs()
            upper = corr.where(
                np.triu(np.ones(corr.shape, dtype=bool), k=1)
            )
            for col in upper.columns:
                if col in dropped_corr:
                    continue
                partners = upper.index[upper[col] > self.correlation_threshold]
                dropped_corr.extend(p for p in partners if p not in dropped_corr)
        self.dropped_correlated_ = sorted(set(dropped_corr))
        self.selected_ = [c for c in remaining if c not in self.dropped_correlated_]

        if not self.selected_:  # never leave zero features
            self.selected_ = remaining or cols
        logger.info(
            "Feature selection: %d -> %d (low-var=%d, corr=%d)",
            len(cols), len(self.selected_),
            len(self.dropped_low_variance_), len(self.dropped_correlated_),
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return ``X`` restricted to the selected feature columns."""
        return X[self.selected_].copy()

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Fit then transform in one call."""
        return self.fit(X).transform(X)
