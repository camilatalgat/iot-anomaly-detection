#!/usr/bin/env python3
"""Guide/assist downloading the TON_IoT processed network-traffic CSVs.

This script never invents a direct URL and never downloads an unofficial copy
automatically. It prints the official instructions and, if you have already
placed an archive in the raw folder, offers to extract supported formats.

Usage:
    python scripts/download_dataset.py --dataset ton_iot
"""

from __future__ import annotations

import argparse
import gzip
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]

OFFICIAL_PAGE = "https://research.unsw.edu.au/projects/toniot-datasets"
RAW_DIR = _ROOT / "data" / "raw" / "ton_iot"

INSTRUCTIONS = f"""
================================================================
 Downloading the TON_IoT Dataset (processed network traffic)
================================================================
1. Open the official UNSW Canberra Cyber page:
       {OFFICIAL_PAGE}

2. Find the TON_IoT dataset download section.

3. Download ONLY the processed *network traffic* CSV files
   (network-flow features + labels). You do NOT need:
       - raw PCAP files
       - Windows telemetry
       - Linux telemetry
       - IoT sensor telemetry
       - the full raw dataset collections

4. If the page redirects to official cloud storage, follow the
   link provided by UNSW. Do not use unofficial mirrors as the
   primary source when the official one is available.

5. Place the downloaded CSVs (or an archive of them) into:
       {RAW_DIR}

   The loader searches this folder recursively for *.csv, so the
   exact archive name and any sub-folders do not matter.

6. Then run:
       python scripts/verify_dataset.py --dataset ton_iot
       python scripts/prepare_dataset.py --dataset ton_iot
================================================================
"""

ARCHIVE_SUFFIXES = (".zip", ".gz", ".tar", ".tgz", ".7z")


def _find_archives(folder: Path) -> list[Path]:
    files = []
    for p in folder.rglob("*"):
        if p.is_file() and p.name.lower().endswith(ARCHIVE_SUFFIXES):
            files.append(p)
    return files


def _extract(archive: Path, dest: Path) -> bool:
    """Extract a supported archive. Returns True on success."""
    name = archive.name.lower()
    try:
        if name.endswith(".zip"):
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(dest)
        elif name.endswith((".tar", ".tgz")) or name.endswith(".tar.gz"):
            with tarfile.open(archive) as tf:
                tf.extractall(dest)  # noqa: S202 - trusted local user archive
        elif name.endswith(".gz"):
            out = dest / archive.stem
            with gzip.open(archive, "rb") as fin, out.open("wb") as fout:
                shutil.copyfileobj(fin, fout)
        elif name.endswith(".7z"):
            try:
                import py7zr
            except ImportError:
                print(f"[skip] {archive.name}: install 'py7zr' to extract .7z.")
                return False
            with py7zr.SevenZipFile(archive, "r") as z:
                z.extractall(dest)
        else:
            return False
        print(f"[ok] extracted {archive.name}")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[error] failed to extract {archive.name}: {exc}")
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="TON_IoT download helper.")
    parser.add_argument("--dataset", default="ton_iot")
    parser.add_argument("--extract", action="store_true",
                        help="Extract any supported archives already present.")
    args = parser.parse_args()

    if args.dataset.lower() != "ton_iot":
        print(f"Only 'ton_iot' is supported (got '{args.dataset}').")
        return 2

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(INSTRUCTIONS)

    csvs = list(RAW_DIR.rglob("*.csv"))
    archives = _find_archives(RAW_DIR)
    print(f"Current status in {RAW_DIR}:")
    print(f"  CSV files : {len(csvs)}")
    print(f"  Archives  : {len(archives)}")

    if archives and (args.extract or _confirm("Extract archives now?")):
        for arc in archives:
            _extract(arc, RAW_DIR)
        csvs = list(RAW_DIR.rglob("*.csv"))
        print(f"\nAfter extraction: {len(csvs)} CSV file(s).")

    if not csvs:
        print("\nNo CSV files yet. Follow the steps above, then re-run "
              "verify_dataset.py.")
        return 1
    print("\nCSV files are present. Next: verify and prepare the dataset.")
    return 0


def _confirm(prompt: str) -> bool:
    if not sys.stdin.isatty():
        return False
    return input(f"{prompt} [y/N] ").strip().lower() in ("y", "yes")


if __name__ == "__main__":
    raise SystemExit(main())
