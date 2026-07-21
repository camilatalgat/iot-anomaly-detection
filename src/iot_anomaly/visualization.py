"""Academic-quality figure generation (matplotlib, 300 DPI, headless).

Every figure has titles, axis labels and legends and is saved at 300 DPI so it
can be dropped straight into a university report.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

logger = logging.getLogger(__name__)
DPI = 300


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_class_distribution(y: np.ndarray, path: Path) -> None:
    counts = [int((y == 0).sum()), int((y == 1).sum())]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Normal", "Attack"], counts, color=["#4C72B0", "#C44E52"])
    ax.bar_label(bars)
    ax.set_ylabel("Number of records")
    ax.set_title("Class Distribution")
    _save(fig, path)


def plot_missing_values(missing_frac: pd.Series, path: Path) -> None:
    if missing_frac is None or missing_frac.empty:
        return
    top = missing_frac.sort_values(ascending=False).head(25)
    fig, ax = plt.subplots(figsize=(8, max(4, 0.3 * len(top))))
    ax.barh(top.index[::-1], top.values[::-1], color="#DD8452")
    ax.set_xlabel("Fraction missing (raw)")
    ax.set_title("Missing Values by Column (top 25)")
    _save(fig, path)


def plot_correlation_matrix(X: pd.DataFrame, path: Path) -> None:
    if X.shape[1] < 2:
        return
    corr = X.corr().to_numpy()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_title("Feature Correlation Matrix")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks([])
    ax.set_yticks([])
    _save(fig, path)


def plot_roc_curves(y: np.ndarray, scores: dict[str, np.ndarray], path: Path) -> None:
    if len(np.unique(y)) < 2:
        return
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for name, s in scores.items():
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, lw=1.8, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Test Set")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_pr_curves(y: np.ndarray, scores: dict[str, np.ndarray], path: Path) -> None:
    if len(np.unique(y)) < 2:
        return
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for name, s in scores.items():
        precision, recall, _ = precision_recall_curve(y, s)
        ax.plot(recall, precision, lw=1.8, label=f"{name} (AP-area={auc(recall, precision):.3f})")
    ax.axhline(float((y == 1).mean()), ls="--", color="grey", lw=1, label="Baseline")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall Curves — Test Set")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_confusion(y: np.ndarray, y_pred: np.ndarray, name: str, path: Path) -> None:
    cm = confusion_matrix(y, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Normal", "Attack"])
    ax.set_yticks([0, 1], ["Normal", "Attack"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {name}")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _save(fig, path)


def plot_score_distribution(y: np.ndarray, scores: np.ndarray, threshold: float,
                            path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.hist(scores[y == 0], bins=40, alpha=0.6, density=True, label="Normal")
    ax.hist(scores[y == 1], bins=40, alpha=0.6, density=True, label="Attack")
    ax.axvline(threshold, color="black", ls="--", lw=1.5,
               label=f"Threshold={threshold:.3f}")
    ax.set_xlabel("Ensemble anomaly score")
    ax.set_ylabel("Density")
    ax.set_title("Anomaly Score Distribution — Test Set")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_bar_metric(values: dict[str, float], title: str, ylabel: str, path: Path) -> None:
    if not values:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    names = list(values.keys())
    bars = ax.bar(names, [values[n] for n in names], color="#55A868")
    ax.bar_label(bars, fmt="%.3g")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=20)
    _save(fig, path)


def plot_scalability(df: pd.DataFrame, path: Path) -> None:
    if df is None or df.empty:
        return
    fig, ax1 = plt.subplots(figsize=(7, 5))
    ax1.plot(df["rows"], df["train_time_sec"], "-o", color="#4C72B0", label="Train time (s)")
    ax1.set_xlabel("Rows")
    ax1.set_ylabel("Train time (s)", color="#4C72B0")
    ax2 = ax1.twinx()
    ax2.plot(df["rows"], df["f1"], "-s", color="#C44E52", label="F1")
    ax2.set_ylabel("F1", color="#C44E52")
    ax1.set_title("Scalability — Time and F1 vs Dataset Size")
    _save(fig, path)


def plot_tradeoff(f1: dict[str, float], latency_ms: dict[str, float], path: Path) -> None:
    common = [n for n in f1 if n in latency_ms]
    if not common:
        return
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for n in common:
        ax.scatter(latency_ms[n], f1[n], s=60)
        ax.annotate(n, (latency_ms[n], f1[n]), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Latency per record (ms)")
    ax.set_ylabel("F1")
    ax.set_title("Performance–Efficiency Trade-off")
    ax.grid(alpha=0.3)
    _save(fig, path)


def generate_all(figures_dir: str | Path, ctx: dict[str, Any]) -> list[str]:
    """Generate the full figure set from a context dict.

    Best-effort: a failing individual plot logs a warning and is skipped so one
    bad figure never aborts a completed experiment. Returns written paths.
    """
    fdir = Path(figures_dir)
    fdir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    def _do(fname: str, fn, *args) -> None:
        path = fdir / fname
        try:
            fn(*args, path)
            if path.exists():
                written.append(str(path))
        except Exception as exc:  # noqa: BLE001 - logged, not silenced
            logger.warning("Figure '%s' failed: %s", fname, exc)

    y = ctx["y_test"]
    _do("class_distribution.png", plot_class_distribution, y)
    _do("missing_values.png", plot_missing_values, ctx.get("missing_frac"))
    _do("correlation_matrix.png", plot_correlation_matrix, ctx["X_train"])
    _do("roc_curves.png", plot_roc_curves, y, ctx["scores"])
    _do("precision_recall_curves.png", plot_pr_curves, y, ctx["scores"])
    for name, pred in ctx["preds"].items():
        _do(f"confusion_matrix_{name}.png", plot_confusion, y, pred, name)
    _do("anomaly_score_distribution.png", plot_score_distribution,
        y, ctx["ensemble_scores"], ctx["threshold"])
    _do("model_f1_comparison.png", plot_bar_metric, ctx["f1"], "Model F1 Comparison", "F1")
    _do("latency_comparison.png", plot_bar_metric, ctx["latency_ms"],
        "Inference Latency Comparison", "ms / record")
    _do("memory_comparison.png", plot_bar_metric, ctx["memory_mb"],
        "Peak Memory Comparison", "MB")
    _do("scalability_comparison.png", plot_scalability, ctx.get("scalability_df"))
    _do("accuracy_efficiency_tradeoff.png", plot_tradeoff, ctx["f1"], ctx["latency_ms"])
    logger.info("Generated %d figures.", len(written))
    return written
