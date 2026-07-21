# IoT Anomaly Detection using Machine Learning (TON_IoT, CPU-only)

Anomaly detection on **real TON_IoT network-traffic** flows using classical and
neural unsupervised detectors, an autoencoder–Isolation-Forest hybrid, and a
weighted soft-voting ensemble. Everything runs on **CPU** — no GPU, no CUDA.

> **Data honesty:** this repository ships the *complete, runnable code*. This repository includes the complete runnable code, trained deployment artifacts, and the final experiment outputs. The TON_IoT dataset itself is not included and must be downloaded separately from the official source. All metrics, tables and figures are computed on **your
> machine** from the **real dataset you download**. No synthetic data is ever
> substituted; if the dataset is missing, the pipeline stops and prints the
> download instructions.

---

## 1. Research objective

Detect anomalous / attack traffic in IoT network flows by learning a model of
*benign* behaviour and flagging deviations, then compare detectors on
imbalance-aware metrics (F1, recall, PR-AUC, MCC, FPR) and on CPU efficiency
(latency, memory).

## 2. System architecture

```
raw CSVs -> load (chunked, sampled) -> clean + label-map -> Parquet
         -> split (train/val/test) -> scale + encode (fit on train only)
         -> feature selection (fit on train only)
         -> train detectors on benign -> normalise scores
         -> calibrate thresholds on validation -> evaluate on test
         -> hybrid + weighted ensemble -> figures + tables -> save models
         -> FastAPI backend for inference
```

## 3. Implemented models

- **Isolation Forest**
- **Local Outlier Factor** (novelty mode)
- **One-Class SVM** (optional; disabled by default — slow on large data)
- **Feed-forward Autoencoder** (PyTorch, CPU, trained on benign only)
- **Hybrid** Autoencoder latent features → Isolation Forest
- **Weighted soft-voting ensemble** (configurable manual or validation-based
weights; threshold calibrated on the validation set)

All detectors expose the same interface and emit **continuous anomaly scores
where higher = more anomalous**; scores are normalised to `[0, 1]` before being
combined.

## 4. CPU-only requirement

No CUDA/cuDNN/NVIDIA drivers or GPU libraries are required. PyTorch runs on
`torch.device("cpu")` with float32 tensors, mini-batches and early stopping.
Target hardware: 4–8 CPU cores, 8–16 GB RAM, no dedicated GPU.

## 5. Supported Python

Python **3.10 or 3.11**.

## 6. Installation

**Windows PowerShell**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Windows Command Prompt**
```bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Linux / macOS**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If pip installs a CUDA build of PyTorch, force the CPU wheel:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 7. Downloading the TON_IoT Dataset

Publisher: **UNSW Canberra Cyber, University of New South Wales.**

**Step 1 — Open the official page**
```
https://research.unsw.edu.au/projects/toniot-datasets
```

**Step 2 — Find the dataset download section** on that page.

**Step 3 — Select the correct component.** Download the **processed TON_IoT
network-traffic CSV files** (network-flow features + labels). You do **not** need
raw PCAPs, Windows telemetry, Linux telemetry, IoT sensor telemetry, or the full
raw collections.

**Step 4 — Download the archive.** If the page redirects to official cloud
storage, follow the UNSW-provided link. Do not use unofficial mirrors as the
primary source when the official one is available.

**Step 5 — Create the dataset directory**

PowerShell:
```powershell
New-Item -ItemType Directory -Force -Path data/raw/ton_iot
```
Command Prompt:
```bat
mkdir data\raw\ton_iot
```
Linux/macOS:
```bash
mkdir -p data/raw/ton_iot
```

**Step 6 — Extract** all processed network-traffic CSVs into `data/raw/ton_iot/`.
Sub-folders are fine; the loader searches recursively for `*.csv` and does not
depend on the archive name:
```
data/raw/ton_iot/
├── network_file_1.csv
├── network_file_2.csv
└── ...
```
Helper (prints instructions, and can extract archives you already placed there):
```bash
python scripts/download_dataset.py --dataset ton_iot --extract
```

**Step 7 — Verify**
```bash
python scripts/verify_dataset.py --dataset ton_iot
```

**Step 8 — Prepare (clean → Parquet + report)**
```bash
python scripts/prepare_dataset.py --dataset ton_iot
```

**Step 9 — Run the full pipeline**
```bash
python run_pipeline.py --config configs/ton_iot.yaml
```

## 8. Full command sequence

```bash
python scripts/check_environment.py
python scripts/download_dataset.py --dataset ton_iot
python scripts/verify_dataset.py --dataset ton_iot
python scripts/prepare_dataset.py --dataset ton_iot
python run_pipeline.py --config configs/ton_iot.yaml
python run_api.py
```

Useful pipeline flags:
```
--max-rows N            cap real rows used (default from config)
--chunk-size N          CSV read chunk size
--seed N                master random seed
--skip-preparation      reuse the existing processed Parquet
--models a,b,c          enable a subset, e.g. isolation_forest,autoencoder,hybrid
--run-scalability       run the real-subset scalability experiment
--run-feature-comparison  compare feature-selection settings
--data-dir / --output-dir  override paths
```

## 9. Outputs

Each run creates `outputs/experiment_runs/YYYY-MM-DD_HH-MM-SS/` containing the
used config, `environment.json`, dataset & cleaning summaries, selected features,
`model_metrics.{csv,json}`, `efficiency_metrics.csv`, `predictions.csv`,
`anomaly_scores.csv`, `training_history.csv`, a `figures/` folder (ROC/PR curves,
confusion matrices, score distributions, comparisons — 300 DPI) and a `tables/`
folder (`.xlsx`). Trained models, preprocessors and metadata are saved under
`models/`.

## 10. Backend API

```bash
python run_api.py           # or: uvicorn src.iot_anomaly.api:app --host 127.0.0.1 --port 8000
```
Swagger UI: `http://127.0.0.1:8000/docs`. Endpoints: `GET /health`, `GET /models`,
`GET /experiments`, `POST /predict-record`, `POST /predict-file` (CSV upload,
50 MB limit; results saved under `outputs/predictions/`). The API reuses the
exact training-time preprocessing and ensemble weights.

## 11. Evaluation metrics

Accuracy, precision, recall, F1, specificity, balanced accuracy, MCC, ROC-AUC,
PR-AUC, FPR, FNR, confusion matrix, plus efficiency (train/inference time,
latency per record, throughput, peak memory, model size). Because TON_IoT is
imbalanced, prioritise **F1, recall, PR-AUC, MCC and FPR** over raw accuracy.

## 12. Expected hardware

4–8 CPU cores, 8–16 GB RAM, no dedicated GPU. Reduce `run.max_rows` if RAM is
tight; the loader also stops early if free RAM drops below ~512 MB.

## 13. Troubleshooting

- **"No CSV files found"** → dataset not placed in `data/raw/ton_iot/`; see §7.
- **"Could not resolve a label column"** → the error lists available columns;
  add the real name to `label_candidates` in `src/iot_anomaly/dataset_adapter.py`.
- **CUDA wheel of torch installed** → reinstall the CPU wheel (§6).
- **Out of memory** → lower `run.max_rows` / `run.chunk_size`, disable OCSVM.
- **API returns 503** → no trained model yet; run `run_pipeline.py` first.

## 14. Limitations

Uses a representative subset (default cap `run.max_rows`) of real rows for
tractable CPU runtime; the run records whether a subset or the full set was used.
Unsupervised detectors are trained on benign traffic; labels are used only for
validation threshold calibration and final test evaluation.

## 15. Reproducibility

Fixed seeds for Python, NumPy, scikit-learn and PyTorch. Every run stores the
config, environment, package versions, seed, source files/sizes, row counts,
selected features, thresholds and metrics under its run directory.

## 16. Academic citation

Cite the TON_IoT dataset via the UNSW Canberra Cyber project page
(https://research.unsw.edu.au/projects/toniot-datasets) and the associated
publications by Moustafa et al. Follow the citation guidance provided on the
official page for the exact references and terms of use.

## 17. Project layout

```
iot_anomaly_detection/
├── run_pipeline.py, run_api.py, config.yaml
├── configs/ton_iot.yaml
├── scripts/            check_environment, download_dataset, verify_dataset, prepare_dataset
├── src/iot_anomaly/    config, data_loader, data_cleaner, preprocessing,
│                       feature_selection, dataset_adapter, models, autoencoder,
│                       ensemble, training, evaluation, visualization,
│                       model_storage, experiment, api
├── tests/              unit + light integration tests
├── data/  models/  outputs/
```

## Deployment note

The API currently uses a manually weighted ensemble:

- Isolation Forest: 0.20
- LOF: 0.55
- Hybrid AE-IF: 0.25

This configuration prioritises attack recall and achieved zero false negatives
on the main test set. However, it produced a comparatively high false-positive
rate. LOF is recommended when balanced benign/attack discrimination is required.

| Model | F1 | Recall | Specificity | ROC-AUC | PR-AUC | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 0.9298 | 0.9885 | 0.6232 | 0.8126 | 0.8670 | 0.3768 |
| LOF | 0.9296 | 0.9115 | 0.8644 | 0.9395 | 0.9747 | 0.1356 |
| Hybrid | 0.9305 | 0.9980 | 0.5980 | 0.7093 | 0.7858 | 0.4020 |
| Ensemble | 0.9311 | 1.0000 | 0.5955 | 0.9189 | 0.9610 | 0.4045 |

