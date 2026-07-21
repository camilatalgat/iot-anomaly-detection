"""Configuration loading and validation.

The YAML config is loaded into a light :class:`Config` wrapper that exposes
dotted-path access and validates that all required sections/keys are present,
so misconfiguration fails early with a clear message rather than deep inside
the pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# Required (section, key) pairs. Presence is checked; types are checked lightly.
_REQUIRED: dict[str, tuple[str, ...]] = {
    "dataset": ("name", "raw_dir", "processed_dir", "processed_file"),
    "output": ("base_dir", "models_dir"),
    "run": ("seed", "max_rows", "chunk_size", "n_workers"),
    "split": ("train_ratio", "val_ratio", "test_ratio"),
    "cleaning": ("missing_value_threshold", "near_constant_threshold"),
    "feature_selection": ("enable", "variance_threshold", "correlation_threshold"),
    "preprocessing": ("scaler",),
    "models": ("isolation_forest", "lof", "autoencoder", "hybrid"),
    "ensemble": ("members", "weight_mode"),
    "threshold": ("method",),
    "logging": ("level", "dir"),
}


class Config:
    """Validated configuration wrapper with dotted-path access.

    Example:
        >>> cfg = Config.load("configs/ton_iot.yaml")
        >>> cfg.get("models.isolation_forest.n_estimators")
        200
    """

    def __init__(self, data: dict[str, Any], source: Path | None = None) -> None:
        self._data = data
        self.source = source
        self.validate()

    # ------------------------------------------------------------------ #
    @classmethod
    def load(cls, path: str | Path) -> "Config":
        """Load and validate a YAML configuration file.

        Args:
            path: Path to the YAML file.

        Returns:
            A validated :class:`Config`.

        Raises:
            FileNotFoundError: If the file is absent.
            ValueError: If the YAML is empty or invalid.
        """
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Config file not found: {p}")
        with p.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if not isinstance(data, dict):
            raise ValueError(f"Config file is empty or malformed: {p}")
        return cls(data, source=p)

    # ------------------------------------------------------------------ #
    def get(self, dotted: str, default: Any = None) -> Any:
        """Return a value by dotted path, e.g. ``'models.lof.n_neighbors'``."""
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set(self, dotted: str, value: Any) -> None:
        """Set a value by dotted path, creating intermediate dicts as needed."""
        parts = dotted.split(".")
        node = self._data
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value

    def section(self, name: str) -> dict[str, Any]:
        """Return a whole config section as a dict (empty if absent)."""
        node = self._data.get(name, {})
        return node if isinstance(node, dict) else {}

    def as_dict(self) -> dict[str, Any]:
        """Return a deep-ish copy of the raw config dictionary."""
        import copy

        return copy.deepcopy(self._data)

    # ------------------------------------------------------------------ #
    def validate(self) -> None:
        """Validate required sections, keys and split ratios.

        Raises:
            ValueError: On any missing key or inconsistent ratio set.
        """
        for section, keys in _REQUIRED.items():
            if section not in self._data:
                raise ValueError(f"Config missing required section: '{section}'")
            for key in keys:
                if key not in self._data[section]:
                    raise ValueError(
                        f"Config missing required key: '{section}.{key}'"
                    )

        tr = float(self.get("split.train_ratio"))
        va = float(self.get("split.val_ratio"))
        te = float(self.get("split.test_ratio"))
        if abs((tr + va + te) - 1.0) > 1e-6:
            raise ValueError(
                f"split ratios must sum to 1.0 (got {tr}+{va}+{te}={tr+va+te})."
            )
        if min(tr, va, te) <= 0:
            raise ValueError("All split ratios must be > 0.")

        scaler = str(self.get("preprocessing.scaler")).lower()
        if scaler not in ("robust", "standard"):
            raise ValueError("preprocessing.scaler must be 'robust' or 'standard'.")

        wm = str(self.get("ensemble.weight_mode")).lower()
        if wm not in ("equal", "manual", "validation"):
            raise ValueError(
                "ensemble.weight_mode must be 'equal', 'manual' or 'validation'."
            )

        tm = str(self.get("threshold.method")).lower()
        if tm not in ("percentile", "best_f1", "target_fpr"):
            raise ValueError(
                "threshold.method must be 'percentile', 'best_f1' or 'target_fpr'."
            )
