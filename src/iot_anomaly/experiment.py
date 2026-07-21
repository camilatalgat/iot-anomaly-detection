"""Experiment runner: evaluate, tabulate, plot, persist — into a timestamped dir.

All numbers written here come from actual model execution on the data provided;
nothing is hard-coded. If the input is missing the pipeline stops earlier and
never substitutes synthetic data.
"""

from __future__ import annotations

import json
import logging
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

from . import __version__, set_global_seeds
from .config import Config
from .data_cleaner import LABEL_COL, clean
from .dataset_adapter import get_adapter
from .ensemble import calibrate_threshold, compute_weights, soft_vote
from .evaluation import compute_metrics
from .model_storage import save_deployment
from .preprocessing import prepare_splits
from .training import TrainingArtifacts, train_and_score
from . import visualization

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Run directory + environment
# --------------------------------------------------------------------------- #
def make_run_dir(base_output: str | Path) -> Path:
    """Create and return a timestamped experiment directory."""
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = Path(base_output) / "experiment_runs" / stamp
    for sub in ("", "figures", "tables"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    return run_dir


def collect_environment(cfg: Config) -> dict[str, Any]:
    """Return a reproducibility snapshot of the runtime environment."""
    vm = psutil.virtual_memory()
    versions = {}
    for mod in ("numpy", "pandas", "scipy", "sklearn", "torch", "matplotlib"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            versions[mod] = "not-installed"
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tool_version": __version__,
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / (1024 ** 3), 2),
        "ram_available_gb": round(vm.available / (1024 ** 3), 2),
        "seed": int(cfg.get("run.seed", 42)),
        "package_versions": versions,
        "device": "cpu",
    }


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def _evaluate(cfg: Config, data, art: TrainingArtifacts) -> dict[str, Any]:
    """Compute per-model and ensemble metrics using validation-chosen thresholds."""
    y_val, y_test = data.y_val, data.y_test
    method = str(cfg.get("threshold.method", "best_f1"))
    pct = float(cfg.get("threshold.percentile", 95))
    tfpr = float(cfg.get("threshold.target_fpr", 0.05))

    # Per-model: threshold on validation, evaluate on test.
    per_model_metrics: dict[str, Any] = {}
    preds: dict[str, np.ndarray] = {}
    thresholds: dict[str, float] = {}
    for name in art.test_scores:
        thr = calibrate_threshold(y_val, art.val_scores[name], method, pct, tfpr)
        thresholds[name] = thr
        pred = (art.test_scores[name] >= thr).astype(int)
        preds[name] = pred
        per_model_metrics[name] = compute_metrics(y_test, art.test_scores[name], pred)

    # Ensemble.
    members = [m for m in cfg.get("ensemble.members", list(art.test_scores))
               if m in art.test_scores]
    val_sub = {m: art.val_scores[m] for m in members}
    test_sub = {m: art.test_scores[m] for m in members}
    weights = compute_weights(
        val_sub, y_val, str(cfg.get("ensemble.weight_mode", "validation")),
        cfg.get("ensemble.manual_weights"),
    )
    ens_val = soft_vote(val_sub, weights)
    ens_test = soft_vote(test_sub, weights)
    ens_thr = calibrate_threshold(y_val, ens_val, method, pct, tfpr)
    ens_pred = (ens_test >= ens_thr).astype(int)
    preds["ensemble"] = ens_pred
    per_model_metrics["ensemble"] = compute_metrics(y_test, ens_test, ens_pred)

    # Equal-weight ensemble for the comparison table.
    eq_weights = {m: 1.0 / len(members) for m in members}
    eq_test = soft_vote(test_sub, eq_weights)
    eq_val = soft_vote(val_sub, eq_weights)
    eq_thr = calibrate_threshold(y_val, eq_val, method, pct, tfpr)
    eq_metrics = compute_metrics(y_test, eq_test, (eq_test >= eq_thr).astype(int))

    return {
        "per_model_metrics": per_model_metrics,
        "preds": preds,
        "thresholds": thresholds,
        "ensemble_threshold": ens_thr,
        "ensemble_weights": weights,
        "ensemble_val_scores": ens_val,
        "ensemble_test_scores": ens_test,
        "equal_ensemble_metrics": eq_metrics,
        "members": members,
    }


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def _write_table(df: pd.DataFrame, run_dir: Path, name: str) -> None:
    """Write a DataFrame as both CSV (root) and Excel (tables/)."""
    df.to_csv(run_dir / f"{name}.csv", index=False)
    try:
        df.to_excel(run_dir / "tables" / f"{name}.xlsx", index=False, engine="openpyxl")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Excel export for %s failed: %s", name, exc)


def _metrics_frame(per_model: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for name, m in per_model.items():
        rows.append({
            "model": name, "accuracy": m["accuracy"], "precision": m["precision"],
            "recall": m["recall"], "f1": m["f1"], "specificity": m["specificity"],
            "balanced_accuracy": m["balanced_accuracy"], "mcc": m["mcc"],
            "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"],
            "fpr": m["false_positive_rate"], "fnr": m["false_negative_rate"],
            "tn": m["confusion_matrix"]["tn"], "fp": m["confusion_matrix"]["fp"],
            "fn": m["confusion_matrix"]["fn"], "tp": m["confusion_matrix"]["tp"],
        })
    return pd.DataFrame(rows)


def _efficiency_frame(efficiency: dict[str, dict], model_sizes: dict[str, int]) -> pd.DataFrame:
    rows = []
    for name, e in efficiency.items():
        rows.append({
            "model": name,
            "train_time_sec": e["train_time_sec"],
            "inference_time_sec": e["inference_time_sec"],
            "latency_per_row_ms": e["latency_per_row_ms"],
            "rows_per_second": e["rows_per_second"],
            "peak_memory_mb": e["peak_memory_mb"],
            "model_size_bytes": model_sizes.get(name, 0),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Scalability & feature-selection experiments (real data subsets)
# --------------------------------------------------------------------------- #
def run_scalability(cfg: Config, cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Re-run training on increasing real-data subsets; measure time/F1."""
    counts = cfg.get("scalability.row_counts", [])
    if not counts:
        return pd.DataFrame()
    seed = int(cfg.get("run.seed", 42))
    rows = []
    for n in counts:
        n = int(n)
        if n > len(cleaned_df):
            logger.info("Scalability: skip %d (only %d rows available).", n, len(cleaned_df))
            continue
        subset = cleaned_df.sample(n=n, random_state=seed).reset_index(drop=True)
        # Guard: subset must contain both classes.
        if subset[LABEL_COL].nunique() < 2:
            continue
        data = prepare_splits(
            subset, str(cfg.get("preprocessing.scaler", "robust")),
            (float(cfg.get("split.train_ratio")), float(cfg.get("split.val_ratio")),
             float(cfg.get("split.test_ratio"))),
            seed, cfg.section("feature_selection"), bool(cfg.get("split.temporal", False)),
        )
        art = train_and_score(cfg, data)
        ev = _evaluate(cfg, data, art)
        total_train = sum(e["train_time_sec"] for e in art.efficiency.values())
        rows.append({
            "rows": n,
            "train_time_sec": round(total_train, 3),
            "inference_time_sec": round(
                sum(e["inference_time_sec"] for e in art.efficiency.values()), 3),
            "peak_memory_mb": round(max(e["peak_memory_mb"] for e in art.efficiency.values()), 3),
            "f1": round(ev["per_model_metrics"]["ensemble"]["f1"], 4),
        })
    return pd.DataFrame(rows)


def run_feature_comparison(cfg: Config, cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Compare ensemble F1 under different feature-selection settings."""
    seed = int(cfg.get("run.seed", 42))
    ratios = (float(cfg.get("split.train_ratio")), float(cfg.get("split.val_ratio")),
              float(cfg.get("split.test_ratio")))
    scaler = str(cfg.get("preprocessing.scaler", "robust"))
    temporal = bool(cfg.get("split.temporal", False))
    settings = {
        "no_selection": {"enable": False},
        "variance_only": {"enable": True, "variance_threshold": 0.0,
                          "correlation_threshold": 1.01},
        "correlation_only": {"enable": True, "variance_threshold": -1.0,
                             "correlation_threshold": float(
                                 cfg.get("feature_selection.correlation_threshold", 0.95))},
        "final_pipeline": cfg.section("feature_selection"),
    }
    rows = []
    for label, fs in settings.items():
        data = prepare_splits(cleaned_df, scaler, ratios, seed, fs, temporal)
        art = train_and_score(cfg, data)
        ev = _evaluate(cfg, data, art)
        rows.append({
            "setting": label,
            "n_features": len(data.feature_names),
            "ensemble_f1": round(ev["per_model_metrics"]["ensemble"]["f1"], 4),
            "ensemble_pr_auc": round(ev["per_model_metrics"]["ensemble"]["pr_auc"], 4),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Main experiment
# --------------------------------------------------------------------------- #
def run_experiment(
    cfg: Config,
    cleaned_df: pd.DataFrame,
    cleaning_report: dict[str, Any],
    load_summary: dict[str, Any],
    missing_frac: pd.Series | None,
    args: Any,
) -> dict[str, Any]:
    """Train, evaluate, plot, tabulate and persist a full experiment run.

    Returns:
        A summary dict (also printed by run_pipeline).
    """
    set_global_seeds(int(cfg.get("run.seed", 42)))
    base_output = str(cfg.get("output.base_dir", "outputs"))
    run_dir = make_run_dir(base_output)
    logger.info("Experiment run dir: %s", run_dir)

    # config + environment + dataset summary
    import yaml

    (run_dir / "config_used.yaml").write_text(
        yaml.safe_dump(cfg.as_dict(), sort_keys=False), encoding="utf-8")
    env = collect_environment(cfg)
    (run_dir / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    # Split + preprocess (leakage-free).
    data = prepare_splits(
        cleaned_df, str(cfg.get("preprocessing.scaler", "robust")),
        (float(cfg.get("split.train_ratio")), float(cfg.get("split.val_ratio")),
         float(cfg.get("split.test_ratio"))),
        int(cfg.get("run.seed", 42)), cfg.section("feature_selection"),
        bool(cfg.get("split.temporal", False)),
    )
    dataset_summary = {
        **load_summary,
        "class_counts": data.class_counts,
        "n_features_selected": len(data.feature_names),
    }
    (run_dir / "dataset_summary.json").write_text(
        json.dumps(dataset_summary, indent=2), encoding="utf-8")
    (run_dir / "cleaning_report.json").write_text(
        json.dumps(cleaning_report, indent=2), encoding="utf-8")
    pd.DataFrame([cleaning_report]).to_csv(run_dir / "cleaning_report.csv", index=False)
    pd.DataFrame({"selected_feature": data.feature_names}).to_csv(
        run_dir / "selected_features.csv", index=False)

    # Train + score + evaluate.
    art = train_and_score(cfg, data)
    ev = _evaluate(cfg, data, art)

    # Persist deployment bundle (models + preprocessing + metadata).
    per_model_meta: dict[str, dict] = {}
    for name in art.models:
        per_model_meta[name] = {
            "hyperparameters": cfg.section("models").get(name, {}),
            "n_training_rows": int(data.class_counts["train_benign"]),
            "random_seed": int(cfg.get("run.seed", 42)),
            "test_metrics": ev["per_model_metrics"].get(name, {}),
            "threshold": ev["thresholds"].get(name),
        }
    written = save_deployment(
        cfg.get("output.models_dir", "models"), data.preprocessor, data.selector,
        data.feature_names, art.models, art.normalizers, ev["ensemble_weights"],
        ev["ensemble_threshold"], cfg.get("dataset.name", "ton_iot"), per_model_meta,
    )
    model_sizes = {n: (Path(p).stat().st_size if Path(p).exists() else 0)
                   for n, p in written.items() if n in art.models}

    # Tables.
    _write_table(_metrics_frame(ev["per_model_metrics"]), run_dir, "model_metrics")
    (run_dir / "model_metrics.json").write_text(
        json.dumps(ev["per_model_metrics"], indent=2), encoding="utf-8")
    _write_table(_efficiency_frame(art.efficiency, model_sizes), run_dir, "efficiency_metrics")

    dataset_char = pd.DataFrame([{
        "dataset": cfg.get("dataset.name"),
        "total_rows_available": load_summary.get("total_rows_available"),
        "rows_used": load_summary.get("selected_rows"),
        "sampling_method": load_summary.get("sampling_method"),
        "final_features": cleaning_report.get("final_features"),
        "normal_records": cleaning_report.get("benign_count"),
        "attack_records": cleaning_report.get("attack_count"),
    }])
    _write_table(dataset_char, run_dir, "dataset_characteristics")

    best_single = max(
        (n for n in ev["per_model_metrics"] if n != "ensemble"),
        key=lambda n: ev["per_model_metrics"][n]["f1"],
    )
    ensemble_cmp = pd.DataFrame([
        {"configuration": f"best_single ({best_single})",
         "f1": ev["per_model_metrics"][best_single]["f1"]},
        {"configuration": "equal_weight_ensemble", "f1": ev["equal_ensemble_metrics"]["f1"]},
        {"configuration": "weighted_ensemble", "f1": ev["per_model_metrics"]["ensemble"]["f1"]},
    ])
    _write_table(ensemble_cmp, run_dir, "ensemble_comparison")

    fs_rows = pd.DataFrame([{
        "n_selected": len(data.feature_names),
        "dropped_low_variance": len(data.selector.dropped_low_variance_),
        "dropped_correlated": len(data.selector.dropped_correlated_),
    }])
    if getattr(args, "run_feature_comparison", False):
        fs_cmp = run_feature_comparison(cfg, cleaned_df)
        _write_table(fs_cmp, run_dir, "feature_selection_results")
    else:
        _write_table(fs_rows, run_dir, "feature_selection_results")

    scalability_df = pd.DataFrame()
    if getattr(args, "run_scalability", False) or cfg.get("scalability.enable", False):
        scalability_df = run_scalability(cfg, cleaned_df)
        if not scalability_df.empty:
            _write_table(scalability_df, run_dir, "scalability_results")

    # Predictions / scores / history.
    pred_df = pd.DataFrame({
        "y_true": data.y_test,
        "ensemble_score": ev["ensemble_test_scores"],
        "prediction": ev["preds"]["ensemble"],
    })
    for name in art.test_scores:
        pred_df[f"score_{name}"] = art.test_scores[name]
    pred_df.to_csv(run_dir / "predictions.csv", index=False)
    pred_df.filter(regex="^score_|^ensemble_score$").assign(y_true=data.y_test) \
        .to_csv(run_dir / "anomaly_scores.csv", index=False)
    if art.autoencoder_history:
        pd.DataFrame(art.autoencoder_history).to_csv(
            run_dir / "training_history.csv", index=False)

    # Figures.
    scores_for_plot = {**art.test_scores, "ensemble": ev["ensemble_test_scores"]}
    ctx = {
        "y_test": data.y_test,
        "X_train": data.X_train,
        "missing_frac": missing_frac,
        "scores": scores_for_plot,
        "preds": ev["preds"],
        "ensemble_scores": ev["ensemble_test_scores"],
        "threshold": ev["ensemble_threshold"],
        "f1": {n: ev["per_model_metrics"][n]["f1"] for n in ev["per_model_metrics"]},
        "latency_ms": {n: art.efficiency[n]["latency_per_row_ms"] for n in art.efficiency},
        "memory_mb": {n: art.efficiency[n]["peak_memory_mb"] for n in art.efficiency},
        "scalability_df": scalability_df,
    }
    visualization.generate_all(run_dir / "figures", ctx)

    summary = {
        "run_dir": str(run_dir),
        "dataset": cfg.get("dataset.name"),
        "rows_used": load_summary.get("selected_rows"),
        "n_features": len(data.feature_names),
        "ensemble_threshold": ev["ensemble_threshold"],
        "ensemble_weights": ev["ensemble_weights"],
        "test_metrics_ensemble": ev["per_model_metrics"]["ensemble"],
        "best_single_model": best_single,
        "models_dir": str(cfg.get("output.models_dir", "models")),
    }
    (run_dir / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    return summary
