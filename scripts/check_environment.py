#!/usr/bin/env python3
"""Check that the environment can run the CPU-only pipeline.

Usage:
    python scripts/check_environment.py [--config configs/ton_iot.yaml]
"""

from __future__ import annotations

import argparse
import importlib
import platform
import shutil
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

import psutil  # noqa: E402

REQUIRED = [
    "pandas", "numpy", "scipy", "sklearn", "torch", "pyarrow",
    "matplotlib", "openpyxl", "joblib", "yaml", "psutil", "tqdm",
    "fastapi", "uvicorn", "pydantic",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Environment check (CPU-only).")
    parser.add_argument("--config", default="configs/ton_iot.yaml")
    args = parser.parse_args()

    print("=" * 64)
    print("IoT Anomaly Detection — Environment Check")
    print("=" * 64)
    print("This project runs on CPU and does not require CUDA or a dedicated GPU.")
    print("-" * 64)

    ok = True

    # Python version
    py = sys.version_info
    py_ok = (py.major, py.minor) in ((3, 10), (3, 11)) or (py.major == 3 and py.minor >= 10)
    print(f"Python version : {platform.python_version()} "
          f"[{'OK' if py_ok else 'WARN: use 3.10/3.11'}]")

    # Packages
    print("\nPackages:")
    for mod in REQUIRED:
        try:
            m = importlib.import_module(mod)
            print(f"  [OK]   {mod:<12} {getattr(m, '__version__', '')}")
        except Exception:
            ok = False
            print(f"  [MISS] {mod:<12} -> pip install -r requirements.txt")

    # CUDA status (must be absent or ignored)
    try:
        import torch
        cuda = torch.cuda.is_available()
        print(f"\nCUDA available : {cuda} (ignored — project uses CPU only)")
    except Exception:
        print("\nCUDA available : torch not installed (CPU-only path unaffected)")

    # Hardware
    vm = psutil.virtual_memory()
    print("\nHardware:")
    print(f"  CPU model            : {platform.processor() or 'unknown'}")
    print(f"  Physical cores       : {psutil.cpu_count(logical=False)}")
    print(f"  Logical cores        : {psutil.cpu_count(logical=True)}")
    print(f"  RAM total / available: {vm.total / 1e9:.1f} / {vm.available / 1e9:.1f} GB")
    disk = shutil.disk_usage(str(_ROOT))
    print(f"  Disk free            : {disk.free / 1e9:.1f} GB")
    if vm.available < 4 * 1e9:
        print("  [WARN] < 4 GB RAM available; reduce run.max_rows in the config.")

    # Project folders
    print("\nProject folders:")
    for sub in ("configs", "src/iot_anomaly", "scripts", "data/raw/ton_iot",
                "outputs", "models"):
        exists = (_ROOT / sub).exists()
        ok = ok and exists
        print(f"  [{'OK' if exists else 'MISS'}] {sub}")

    # Dataset / processed status
    print("\nData status:")
    raw = _ROOT / "data" / "raw" / "ton_iot"
    csvs = list(raw.rglob("*.csv")) if raw.is_dir() else []
    print(f"  Raw CSV files found  : {len(csvs)}")
    try:
        sys.path.insert(0, str(_ROOT / "src"))
        from iot_anomaly.config import Config

        cfg = Config.load(_ROOT / args.config)
        processed = _ROOT / cfg.get("dataset.processed_file")
        print(f"  Processed parquet    : {'present' if processed.exists() else 'absent'}")
    except Exception as exc:
        print(f"  [WARN] Could not read config: {exc}")

    print("\n" + "=" * 64)
    print("Environment check complete.", "ALL GOOD." if ok else "Some items need attention.")
    print("=" * 64)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
