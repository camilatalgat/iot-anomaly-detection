#!/usr/bin/env python3
"""Load, clean and save the TON_IoT dataset as Parquet with a cleaning report.

Usage:
    python scripts/prepare_dataset.py --dataset ton_iot [--config configs/ton_iot.yaml]
                                      [--max-rows N] [--chunk-size N]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

import pandas as pd  # noqa: E402

from iot_anomaly.config import Config  # noqa: E402
from iot_anomaly.data_cleaner import clean  # noqa: E402
from iot_anomaly.data_loader import load_raw  # noqa: E402
from iot_anomaly.dataset_adapter import get_adapter  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("prepare_dataset")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare (clean) the TON_IoT dataset.")
    parser.add_argument("--dataset", default="ton_iot")
    parser.add_argument("--config", default="configs/ton_iot.yaml")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    args = parser.parse_args()

    cfg = Config.load(_ROOT / args.config)
    adapter = get_adapter(args.dataset)
    raw_dir = _ROOT / cfg.get("dataset.raw_dir")
    max_rows = args.max_rows if args.max_rows is not None else int(cfg.get("run.max_rows"))
    chunk = args.chunk_size if args.chunk_size is not None else int(cfg.get("run.chunk_size"))
    seed = int(cfg.get("run.seed"))

    logger.info("Loading raw data (max_rows=%d, chunk=%d)...", max_rows, chunk)
    load = load_raw(raw_dir, adapter, max_rows=max_rows, chunk_size=chunk, seed=seed)

    logger.info("Cleaning...")
    cleaned, report = clean(
        load.frame, adapter, load.label_column,
        missing_value_threshold=float(cfg.get("cleaning.missing_value_threshold")),
        near_constant_threshold=float(cfg.get("cleaning.near_constant_threshold")),
        keep_timestamp=bool(cfg.get("split.temporal", False)),
    )
    report.source_files = load.source_files

    processed_file = _ROOT / cfg.get("dataset.processed_file")
    processed_file.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_parquet(processed_file, index=False)
    report.processed_output_path = str(processed_file)
    logger.info("Saved cleaned Parquet: %s (%d rows)", processed_file, len(cleaned))

    reports_dir = _ROOT / "outputs" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    with (reports_dir / "data_cleaning_report.json").open("w", encoding="utf-8") as fh:
        json.dump(report.to_dict(), fh, indent=2)
    pd.DataFrame([report.to_dict()]).to_csv(
        reports_dir / "data_cleaning_report.csv", index=False)
    logger.info("Cleaning report written to %s", reports_dir)

    print("\nPrepared dataset summary:")
    print(f"  rows (used / available): {report.final_rows} / {load.total_rows_available}")
    print(f"  features                : {report.final_features}")
    print(f"  normal / attack         : {report.benign_count} / {report.attack_count}")
    print(f"  output parquet          : {processed_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
