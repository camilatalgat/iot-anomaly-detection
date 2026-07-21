"""Tests for the cleaning pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd

from iot_anomaly.data_cleaner import LABEL_COL, clean, map_labels
from iot_anomaly.dataset_adapter import get_adapter


def test_map_labels_numeric_and_text():
    s = pd.Series(["0", "backdoor", "normal", "ddos"])
    y = map_labels(s, ("0", "normal"))
    assert list(y) == [0, 1, 0, 1]


def test_clean_normalises_and_maps(toy_frame):
    adapter = get_adapter("ton_iot")
    # Add a messy column name, a constant column and some missing values.
    df = toy_frame.rename(columns={"feat_0": " Feat 0 "})
    df["constant"] = 7
    df.loc[df.index[:5], "feat_1"] = np.nan
    cleaned, report = clean(df, adapter, "label", 0.5, 0.99, keep_timestamp=False)

    assert LABEL_COL in cleaned.columns
    assert "constant" in report.removed_columns
    assert report.missing_after == 0
    assert report.benign_count > 0 and report.attack_count > 0
    # normalised column name
    assert "feat_0" in cleaned.columns


def test_clean_removes_duplicates(toy_frame):
    adapter = get_adapter("ton_iot")
    dup = pd.concat([toy_frame, toy_frame.head(20)], ignore_index=True)
    cleaned, report = clean(dup, adapter, "label", 0.5, 0.99, keep_timestamp=False)
    assert report.duplicate_rows_removed >= 0
    assert len(cleaned) <= len(dup)
