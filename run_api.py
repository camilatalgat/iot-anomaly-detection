#!/usr/bin/env python3
"""Launch the FastAPI backend (CPU-only).

Usage:
    python run_api.py [--host 127.0.0.1] [--port 8000] [--config configs/ton_iot.yaml]

Equivalent to:
    uvicorn src.iot_anomaly.api:app --host 127.0.0.1 --port 8000

Swagger UI: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the anomaly-detection API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--config", default="configs/ton_iot.yaml")
    args = parser.parse_args()

    os.environ["IOT_CONFIG"] = args.config  # picked up by api._get_cfg()
    import uvicorn

    print(f"Starting API on http://{args.host}:{args.port}  (docs at /docs)")
    uvicorn.run("iot_anomaly.api:app", host=args.host, port=args.port, reload=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
