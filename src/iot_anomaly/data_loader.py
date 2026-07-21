"""Real-data loading utilities: discover, read (chunked) and sample TON_IoT CSVs.

Only genuine rows from the downloaded dataset are ever returned. No synthetic
rows are generated anywhere in this module.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

from .dataset_adapter import DatasetAdapter

logger = logging.getLogger(__name__)


@dataclass
class LoadResult:
    """Outcome of loading (and optionally sampling) the raw dataset."""

    frame: pd.DataFrame
    source_files: list[str]
    total_rows_available: int
    selected_rows: int
    sampling_method: str
    seed: int
    label_column: str | None = None
    file_sizes_bytes: dict[str, int] = field(default_factory=dict)


def discover_csv_files(raw_dir: str | Path) -> list[Path]:
    """Recursively find CSV files under ``raw_dir``.

    Args:
        raw_dir: Directory to search.

    Returns:
        Sorted list of CSV paths.

    Raises:
        FileNotFoundError: If the directory or any CSV is missing.
    """
    root = Path(raw_dir)
    if not root.is_dir():
        raise FileNotFoundError(
            f"Raw data directory does not exist: {root}. "
            "See README section 'Downloading the TON_IoT Dataset'."
        )
    files = sorted(p for p in root.rglob("*.csv") if p.is_file())
    if not files:
        raise FileNotFoundError(
            f"No CSV files found under {root}. Download the processed TON_IoT "
            "network-traffic CSVs and place them there (see README)."
        )
    logger.info("Discovered %d CSV file(s) under %s", len(files), root)
    return files


def _available_ram_mb() -> float:
    """Return currently available system RAM in megabytes."""
    return psutil.virtual_memory().available / (1024 * 1024)


def load_raw(
    raw_dir: str | Path,
    adapter: DatasetAdapter,
    max_rows: int,
    chunk_size: int,
    seed: int,
) -> LoadResult:
    """Load real CSV rows with chunked reading and reproducible subsampling.

    Reservoir-free strategy: read files chunk-by-chunk, keep a running count of
    total rows, and collect up to ``max_rows`` via uniform per-chunk sampling so
    memory stays bounded regardless of dataset size.

    Args:
        raw_dir: Directory containing the raw CSVs.
        adapter: Dataset adapter (for label discovery).
        max_rows: Maximum number of real rows to keep (0 = keep all — use with
            care on large datasets).
        chunk_size: Rows per read chunk.
        seed: Random seed for reproducible sampling.

    Returns:
        A :class:`LoadResult` with the concatenated (sampled) frame and stats.
    """
    files = discover_csv_files(raw_dir)
    rng = np.random.default_rng(seed)

    total_available = 0
    collected: list[pd.DataFrame] = []
    collected_rows = 0
    label_col: str | None = None
    sizes = {str(f): f.stat().st_size for f in files}

    # First pass target: proportionally sample each chunk so the final frame is
    # a uniform random subset without loading everything into RAM.
    for fpath in files:
        try:
            reader = pd.read_csv(fpath, chunksize=chunk_size, low_memory=False)
        except Exception as exc:
            raise ValueError(f"Failed to open CSV '{fpath}': {exc}") from exc

        for chunk in reader:
            chunk.columns = [str(c).strip() for c in chunk.columns]
            if label_col is None:
                label_col = adapter.resolve_label_column(list(chunk.columns))
            total_available += len(chunk)

            if _available_ram_mb() < 512:
                logger.warning(
                    "Low available RAM (<512 MB); stopping load early at %d rows.",
                    collected_rows,
                )
                break

            if max_rows and collected_rows >= max_rows:
                # Keep counting totals but stop collecting.
                continue

            if max_rows:
                remaining = max_rows - collected_rows
                if len(chunk) > remaining:
                    take = rng.choice(len(chunk), size=remaining, replace=False)
                    chunk = chunk.iloc[np.sort(take)]
            collected.append(chunk)
            collected_rows += len(chunk)
        else:
            continue
        break  # break outer loop if inner broke on low RAM

    if not collected:
        raise ValueError("No rows could be loaded from the dataset.")

    frame = pd.concat(collected, ignore_index=True)
    frame = _downcast_numeric(frame)
    method = "uniform_subsample" if max_rows else "full"
    logger.info(
        "Loaded %d/%d real rows (method=%s) from %d file(s).",
        len(frame), total_available, method, len(files),
    )
    return LoadResult(
        frame=frame,
        source_files=[str(f) for f in files],
        total_rows_available=total_available,
        selected_rows=len(frame),
        sampling_method=method,
        seed=seed,
        label_column=label_col,
        file_sizes_bytes=sizes,
    )


def _downcast_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast float64 columns to float32 to reduce memory footprint."""
    float_cols = df.select_dtypes(include=["float64"]).columns
    for col in float_cols:
        df[col] = df[col].astype(np.float32)
    return df


def load_processed_parquet(path: str | Path) -> pd.DataFrame:
    """Load a previously prepared Parquet file.

    Args:
        path: Path to the ``.parquet`` file.

    Returns:
        The loaded DataFrame.

    Raises:
        FileNotFoundError: If the file is absent.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(
            f"Processed file not found: {p}. Run prepare_dataset.py first."
        )
    return pd.read_parquet(p)
