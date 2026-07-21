#!/usr/bin/env python3
"""End-to-end TON_IoT anomaly-detection pipeline (CPU-only).

Example:
    python run_pipeline.py --config configs/ton_iot.yaml
    python run_pipeline.py --max-rows 50000 --models isolation_forest,autoencoder
    python run_pipeline.py --skip-preparation --run-scalability

Steps: config -> environment check -> dataset verification -> load -> clean ->
preprocess -> feature selection -> split -> train -> calibrate -> evaluate ->
hybrid + ensemble -> figures -> tables -> save models -> metadata -> summary.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT / "src"))

import pandas as pd  # noqa: E402

from iot_anomaly import set_global_seeds  # noqa: E402
from iot_anomaly.config import Config  # noqa: E402
from iot_anomaly.data_cleaner import clean  # noqa: E402
from iot_anomaly.data_loader import load_processed_parquet, load_raw  # noqa: E402
from iot_anomaly.dataset_adapter import get_adapter  # noqa: E402
from iot_anomaly.experiment import run_experiment  # noqa: E402

ALL_MODELS = ("isolation_forest", "lof", "ocsvm", "autoencoder", "hybrid")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TON_IoT anomaly-detection pipeline.")
    p.add_argument("--config", default="configs/ton_iot.yaml")
    p.add_argument("--data-dir", default=None, help="Override raw data directory.")
    p.add_argument("--output-dir", default=None, help="Override outputs base dir.")
    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument("--chunk-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--skip-preparation", action="store_true",
                   help="Use the existing processed Parquet instead of re-cleaning.")
    p.add_argument("--models", default=None,
                   help="Comma-separated subset to enable, e.g. "
                        "'isolation_forest,autoencoder,hybrid'.")
    p.add_argument("--run-scalability", action="store_true")
    p.add_argument("--run-feature-comparison", action="store_true")
    return p.parse_args()


def apply_overrides(cfg: Config, args: argparse.Namespace) -> None:
    """Apply CLI overrides onto the loaded config."""
    if args.data_dir:
        cfg.set("dataset.raw_dir", args.data_dir)
    if args.output_dir:
        cfg.set("output.base_dir", args.output_dir)
    if args.max_rows is not None:
        cfg.set("run.max_rows", args.max_rows)
    if args.chunk_size is not None:
        cfg.set("run.chunk_size", args.chunk_size)
    if args.seed is not None:
        cfg.set("run.seed", args.seed)
    if args.models:
        wanted = {m.strip() for m in args.models.split(",") if m.strip()}
        for m in ALL_MODELS:
            cfg.set(f"models.{m}.enable", m in wanted)
    cfg.validate()


def setup_logging(cfg: Config) -> None:
    log_dir = _ROOT / cfg.get("logging.dir", "outputs/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    level = getattr(logging, str(cfg.get("logging.level", "INFO")).upper(), logging.INFO)
    handlers = [logging.StreamHandler(sys.stdout),
                logging.FileHandler(log_dir / "pipeline.log", encoding="utf-8")]
    logging.basicConfig(level=level, handlers=handlers,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        force=True)


def main() -> int:
    args = parse_args()
    cfg = Config.load(_ROOT / args.config)
    apply_overrides(cfg, args)
    setup_logging(cfg)
    log = logging.getLogger("run_pipeline")
    set_global_seeds(int(cfg.get("run.seed", 42)))

    adapter = get_adapter(cfg.get("dataset.name", "ton_iot"))
    processed_file = _ROOT / cfg.get("dataset.processed_file")
    missing_frac = None

    if args.skip_preparation and processed_file.exists():
        log.info("Loading processed Parquet: %s", processed_file)
        cleaned = load_processed_parquet(processed_file)
        cleaning_report = {"note": "loaded from existing processed parquet",
                           "final_rows": int(len(cleaned)),
                           "final_features": int(cleaned.shape[1] - 1)}
        load_summary = {"source_files": [str(processed_file)],
                        "total_rows_available": int(len(cleaned)),
                        "selected_rows": int(len(cleaned)),
                        "sampling_method": "preprocessed"}
    else:
        raw_dir = _ROOT / cfg.get("dataset.raw_dir")
        log.info("Loading raw CSVs from %s", raw_dir)
        load = load_raw(
            raw_dir, adapter,
            max_rows=int(cfg.get("run.max_rows")),
            chunk_size=int(cfg.get("run.chunk_size")),
            seed=int(cfg.get("run.seed")),
        )
        # Missing-value fractions on the raw sample (for the figure).
        raw = load.frame.copy()
        raw.columns = [str(c).strip().lower().replace(" ", "_") for c in raw.columns]
        missing_frac = raw.isna().mean()
        missing_frac = missing_frac[missing_frac > 0]

        cleaned, report = clean(
            load.frame, adapter, load.label_column,
            missing_value_threshold=float(cfg.get("cleaning.missing_value_threshold")),
            near_constant_threshold=float(cfg.get("cleaning.near_constant_threshold")),
            keep_timestamp=bool(cfg.get("split.temporal", False)),
        )
        report.source_files = load.source_files
        processed_file.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_parquet(processed_file, index=False)
        report.processed_output_path = str(processed_file)
        cleaning_report = report.to_dict()
        load_summary = {
            "source_files": load.source_files,
            "total_rows_available": load.total_rows_available,
            "selected_rows": load.selected_rows,
            "sampling_method": load.sampling_method,
            "seed": load.seed,
            "file_sizes_bytes": load.file_sizes_bytes,
        }

    summary = run_experiment(cfg, cleaned, cleaning_report, load_summary,
                             missing_frac, args)

    m = summary["test_metrics_ensemble"]
    print("\n" + "=" * 64)
    print("PIPELINE COMPLETE")
    print("=" * 64)
    print(f"Run directory : {summary['run_dir']}")
    print(f"Rows used     : {summary['rows_used']}   Features: {summary['n_features']}")
    print(f"Best single   : {summary['best_single_model']}")
    print("Ensemble (test set):")
    print(f"  F1={m['f1']:.4f}  Recall={m['recall']:.4f}  Precision={m['precision']:.4f}")
    print(f"  PR-AUC={m['pr_auc']:.4f}  ROC-AUC={m['roc_auc']:.4f}  MCC={m['mcc']:.4f}")
    print(f"  FPR={m['false_positive_rate']:.4f}")
    print(f"Models saved  : {summary['models_dir']}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
