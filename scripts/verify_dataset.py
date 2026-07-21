#!/usr/bin/env python3
"""Verify the downloaded TON_IoT dataset before preparation.

Checks: directory exists, CSVs present and non-empty, headers readable, a label
column is detectable, both normal and attack records exist, usable features are
present, enough disk space, and no obviously corrupted files.

Usage:
    python scripts/verify_dataset.py --dataset ton_iot [--config configs/ton_iot.yaml]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

import pandas as pd  # noqa: E402

from iot_anomaly.config import Config  # noqa: E402
from iot_anomaly.data_cleaner import map_labels  # noqa: E402
from iot_anomaly.dataset_adapter import get_adapter  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify TON_IoT dataset.")
    parser.add_argument("--dataset", default="ton_iot")
    parser.add_argument("--config", default="configs/ton_iot.yaml")
    args = parser.parse_args()

    cfg = Config.load(_ROOT / args.config)
    adapter = get_adapter(args.dataset)
    raw_dir = _ROOT / cfg.get("dataset.raw_dir")

    checks: list[tuple[str, bool, str]] = []

    def check(name: str, passed: bool, detail: str = "") -> None:
        checks.append((name, passed, detail))
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}"
              + (f" — {detail}" if detail else ""))

    print("=" * 60)
    print(f"Verifying dataset '{args.dataset}' in {raw_dir}")
    print("=" * 60)

    dir_ok = raw_dir.is_dir()
    check("Raw directory exists", dir_ok, str(raw_dir))
    if not dir_ok:
        _fail_hint()
        return 1

    csvs = sorted(raw_dir.rglob("*.csv"))
    check("CSV files present", bool(csvs), f"{len(csvs)} file(s)")
    if not csvs:
        _fail_hint()
        return 1

    non_empty = [f for f in csvs if f.stat().st_size > 0]
    check("Files are non-empty", len(non_empty) == len(csvs),
          f"{len(non_empty)}/{len(csvs)} non-empty")

    # Disk space vs total dataset size (rough headroom heuristic).
    total_bytes = sum(f.stat().st_size for f in csvs)
    free = shutil.disk_usage(str(raw_dir)).free
    check("Sufficient disk space", free > total_bytes * 2,
          f"free={free/1e9:.1f} GB, data={total_bytes/1e9:.2f} GB")

    label_found = False
    both_classes = False
    usable_features = False
    corrupted: list[str] = []

    for f in csvs:
        try:
            head = pd.read_csv(f, nrows=10000, low_memory=False)
        except Exception as exc:  # noqa: BLE001
            corrupted.append(f"{f.name}: {exc}")
            continue
        head.columns = [str(c).strip() for c in head.columns]
        lab = adapter.resolve_label_column(list(head.columns))
        if lab:
            label_found = True
            try:
                y = map_labels(head[lab], adapter.normal_values)
                both_classes = both_classes or (y.min() != y.max())
            except Exception:
                pass
        feats = [c for c in head.columns
                 if c.lower() != (lab or "").lower()]
        if len(feats) >= 3:
            usable_features = True

    check("Headers readable / not corrupted", not corrupted,
          "; ".join(corrupted[:3]) if corrupted else "all readable")
    check("Label column detectable", label_found,
          f"candidates: {adapter.label_candidates}")
    check("Both normal and attack present (sampled)", both_classes,
          "checked in first 2000 rows/file")
    check("Usable feature columns present", usable_features)

    passed = all(p for _, p, _ in checks)
    print("=" * 60)
    print("Verification", "PASSED." if passed else "FAILED.")
    print("=" * 60)
    if not passed:
        _fail_hint()
    return 0 if passed else 1


def _fail_hint() -> None:
    print("\nDataset missing or incomplete. Download the processed TON_IoT "
          "network-traffic CSVs:")
    print("  python scripts/download_dataset.py --dataset ton_iot")


if __name__ == "__main__":
    raise SystemExit(main())
