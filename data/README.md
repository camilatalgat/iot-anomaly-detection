# Data directory

```
data/
├── raw/
│   └── ton_iot/          <-- put the downloaded TON_IoT network-traffic CSVs here
└── processed/
    └── ton_iot/          <-- ton_iot_cleaned.parquet is written here by prepare_dataset.py
```

## What to place in `data/raw/ton_iot/`

Only the **processed TON_IoT network-traffic CSV files** (network-flow features + labels).
You do **not** need raw PCAPs, Windows/Linux telemetry, or IoT sensor telemetry.

See the project `README.md` section *"Downloading the TON_IoT Dataset"* for exact steps.
The loader searches this folder **recursively** for `*.csv`, so sub-folders are fine and
the exact archive name does not matter.

Official source (UNSW Canberra Cyber):
https://research.unsw.edu.au/projects/toniot-datasets

These directories are intentionally kept empty in version control; the real data is
downloaded locally by each user.
