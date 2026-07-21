"""Dataset adapter describing TON_IoT-specific schema conventions.

Different TON_IoT network CSVs can differ slightly in their columns, so the
adapter never assumes an exact schema: it lists *candidate* names and lets the
loader/cleaner resolve what is actually present in the downloaded files.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DatasetAdapter:
    """Schema hints and cleaning rules for a dataset family.

    Attributes:
        name: Dataset identifier.
        file_patterns: Glob patterns used to discover raw files.
        label_candidates: Possible label-column names (case-insensitive).
        normal_values: Label values meaning "normal / benign".
        attack_type_candidates: Columns describing the attack category (dropped
            from features to avoid label leakage).
        drop_columns: Columns removed outright (identifiers / leakage).
        identifier_candidates: Identifier-like columns (IPs, ports, uids).
        timestamp_candidates: Timestamp columns (used only for temporal split).
    """

    name: str
    file_patterns: tuple[str, ...]
    label_candidates: tuple[str, ...]
    normal_values: tuple[str, ...]
    attack_type_candidates: tuple[str, ...]
    drop_columns: tuple[str, ...]
    identifier_candidates: tuple[str, ...]
    timestamp_candidates: tuple[str, ...]
    extra_leakage_candidates: tuple[str, ...] = field(default_factory=tuple)

    def resolve_label_column(self, columns: list[str]) -> str | None:
        """Return the actual label column present in ``columns`` (or None).

        Matching is case-insensitive.
        """
        lower = {c.lower(): c for c in columns}
        for cand in self.label_candidates:
            if cand.lower() in lower:
                return lower[cand.lower()]
        return None

    def resolve_present(
        self, columns: list[str], candidates: tuple[str, ...]
    ) -> list[str]:
        """Return the subset of ``candidates`` actually present in ``columns``."""
        lower = {c.lower(): c for c in columns}
        return [lower[c.lower()] for c in candidates if c.lower() in lower]


# TON_IoT "Train_Test_Network" processed network-flow schema.
# Column names follow the published TON_IoT network feature list; the loader
# still confirms them against the real headers before use.
TON_IOT_ADAPTER = DatasetAdapter(
    name="ton_iot",
    file_patterns=("*.csv",),
    label_candidates=("label", "Label"),
    normal_values=("0", "normal", "benign"),
    attack_type_candidates=("type", "attack", "attack_cat", "category"),
    drop_columns=("dns_query",),
    identifier_candidates=(
    "src_ip", "dst_ip", "srcip", "dstip",
    "src_port", "dst_port", "sport", "dport",
    "uid", "flow_id",
    "dns_query", "dns_query_name", "query_name",
    ),
    timestamp_candidates=("ts", "timestamp", "time", "stime", "flow_start_time"),
    # 'type' encodes the attack class and would leak the label if kept.
    extra_leakage_candidates=("type", "attack", "attack_cat", "category"),
)

ADAPTERS: dict[str, DatasetAdapter] = {"ton_iot": TON_IOT_ADAPTER}


def get_adapter(name: str) -> DatasetAdapter:
    """Return the adapter for ``name``.

    Raises:
        KeyError: If the dataset is not registered.
    """
    key = name.strip().lower()
    if key not in ADAPTERS:
        raise KeyError(
            f"No dataset adapter for '{name}'. Known: {list(ADAPTERS)}."
        )
    return ADAPTERS[key]
