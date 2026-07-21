"""CPU-only feed-forward autoencoder (PyTorch) and a hybrid AE + Isolation Forest.

The autoencoder is trained on benign traffic only; its per-row reconstruction
error is the anomaly score (higher = more anomalous). Everything runs on the CPU
with float32 tensors — no CUDA, no mixed precision.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)

DEVICE = torch.device("cpu")  # CPU-only by design.


def _as_tensor(X) -> torch.Tensor:
    """Convert a DataFrame/array to a float32 CPU tensor."""
    if isinstance(X, pd.DataFrame):
        X = X.to_numpy(dtype=np.float32)
    arr = np.array(X, dtype=np.float32, copy=True)  # ensure a writable buffer
    return torch.from_numpy(arr).to(DEVICE)


class _AutoencoderNet(nn.Module):
    """Symmetric MLP autoencoder with a bottleneck."""

    def __init__(self, n_features: int, hidden_dims: list[int],
                 bottleneck: int, dropout: float) -> None:
        super().__init__()
        dims = [n_features] + list(hidden_dims) + [bottleneck]
        enc: list[nn.Module] = []
        for i in range(len(dims) - 1):
            enc.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                enc.append(nn.LeakyReLU(0.01))
                if dropout > 0:
                    enc.append(nn.Dropout(dropout))
        self.encoder = nn.Sequential(*enc)

        dec: list[nn.Module] = []
        rdims = list(reversed(dims))
        for i in range(len(rdims) - 1):
            dec.append(nn.Linear(rdims[i], rdims[i + 1]))
            if i < len(rdims) - 2:
                dec.append(nn.LeakyReLU(0.01))
                if dropout > 0:
                    dec.append(nn.Dropout(dropout))
        self.decoder = nn.Sequential(*dec)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


@dataclass
class AutoencoderModel:
    """Reconstruction autoencoder detector (CPU-only)."""

    name: str = "autoencoder"
    hidden_dims: list[int] = field(default_factory=lambda: [128, 64])
    bottleneck: int = 16
    dropout: float = 0.0
    max_epochs: int = 40
    batch_size: int = 512
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    early_stopping_patience: int = 5
    seed: int = 42
    net_: _AutoencoderNet | None = None
    n_features_: int = 0
    threshold_: float | None = None
    history_: list[dict] = field(default_factory=list)

    def fit(self, X_benign) -> "AutoencoderModel":
        """Train on benign rows with an internal val split + early stopping."""
        torch.manual_seed(self.seed)
        X = _as_tensor(X_benign)
        self.n_features_ = X.shape[1]

        # Internal 90/10 split of benign data for early stopping.
        n_val = max(1, int(0.1 * len(X)))
        perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(self.seed))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
        X_tr, X_val = X[tr_idx], X[val_idx]

        self.net_ = _AutoencoderNet(
            self.n_features_, self.hidden_dims, self.bottleneck, self.dropout
        ).to(DEVICE)
        opt = torch.optim.Adam(
            self.net_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
        loss_fn = nn.MSELoss()
        loader = DataLoader(
            TensorDataset(X_tr), batch_size=self.batch_size, shuffle=True, num_workers=0
        )

        best_val, best_state, patience = float("inf"), None, 0
        for epoch in range(self.max_epochs):
            self.net_.train()
            epoch_loss = 0.0
            for (batch,) in loader:
                opt.zero_grad()
                out = self.net_(batch)
                loss = loss_fn(out, batch)
                loss.backward()
                opt.step()
                epoch_loss += loss.item() * len(batch)
            epoch_loss /= len(X_tr)

            self.net_.eval()
            with torch.no_grad():
                val_loss = float(loss_fn(self.net_(X_val), X_val))
            sched.step(val_loss)
            self.history_.append(
                {"epoch": epoch + 1, "train_loss": round(epoch_loss, 6),
                 "val_loss": round(val_loss, 6)}
            )

            if val_loss < best_val - 1e-6:
                best_val, best_state, patience = val_loss, \
                    {k: v.clone() for k, v in self.net_.state_dict().items()}, 0
            else:
                patience += 1
                if patience >= self.early_stopping_patience:
                    logger.info("Autoencoder early-stopped at epoch %d.", epoch + 1)
                    break

        if best_state is not None:
            self.net_.load_state_dict(best_state)
        return self

    def score(self, X) -> np.ndarray:
        """Per-row reconstruction MSE (higher = more anomalous)."""
        if self.net_ is None:
            raise RuntimeError("Autoencoder is not fitted.")
        self.net_.eval()
        Xt = _as_tensor(X)
        with torch.no_grad():
            recon = self.net_(Xt)
            err = torch.mean((Xt - recon) ** 2, dim=1)
        return err.cpu().numpy().astype(np.float64)

    def encode(self, X) -> np.ndarray:
        """Return bottleneck latent features (used by the hybrid model)."""
        if self.net_ is None:
            raise RuntimeError("Autoencoder is not fitted.")
        self.net_.eval()
        with torch.no_grad():
            z = self.net_.encode(_as_tensor(X))
        return z.cpu().numpy().astype(np.float32)

    def save(self, path: str) -> None:
        """Save architecture, weights, threshold and history via torch.save."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "hidden_dims": self.hidden_dims,
                "bottleneck": self.bottleneck,
                "dropout": self.dropout,
                "n_features": self.n_features_,
                "state_dict": self.net_.state_dict() if self.net_ else None,
                "threshold": self.threshold_,
                "history": self.history_,
                "seed": self.seed,
            },
            path,
        )

    @staticmethod
    def load(path: str) -> "AutoencoderModel":
        """Load a model previously saved with :meth:`save`."""
        ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
        model = AutoencoderModel(
            hidden_dims=ckpt["hidden_dims"], bottleneck=ckpt["bottleneck"],
            dropout=ckpt["dropout"], seed=ckpt.get("seed", 42),
        )
        model.n_features_ = ckpt["n_features"]
        model.threshold_ = ckpt.get("threshold")
        model.history_ = ckpt.get("history", [])
        model.net_ = _AutoencoderNet(
            model.n_features_, model.hidden_dims, model.bottleneck, model.dropout
        )
        if ckpt["state_dict"] is not None:
            model.net_.load_state_dict(ckpt["state_dict"])
        model.net_.eval()
        return model


@dataclass
class HybridAEIsolationForest:
    """Hybrid detector: Isolation Forest on autoencoder latent features."""

    name: str = "hybrid"
    autoencoder: AutoencoderModel | None = None
    n_estimators: int = 200
    contamination: str | float = "auto"
    seed: int = 42
    iforest_: IsolationForest | None = None
    _owns_ae: bool = False

    def fit(self, X_benign) -> "HybridAEIsolationForest":
        """Fit the AE (if not already) then Isolation Forest on latent benign."""
        if self.autoencoder is None:
            self.autoencoder = AutoencoderModel(seed=self.seed)
            self.autoencoder.fit(X_benign)
            self._owns_ae = True
        latent = self.autoencoder.encode(X_benign)
        self.iforest_ = IsolationForest(
            n_estimators=self.n_estimators, contamination=self.contamination,
            random_state=self.seed, n_jobs=1,
        ).fit(latent)
        return self

    def score(self, X) -> np.ndarray:
        """Anomaly score from Isolation Forest on the AE latent space."""
        if self.iforest_ is None or self.autoencoder is None:
            raise RuntimeError("Hybrid model is not fitted.")
        latent = self.autoencoder.encode(X)
        return -self.iforest_.score_samples(latent)

    def save(self, path: str) -> None:
        """Save the Isolation Forest and (optionally) the owned autoencoder."""
        import joblib

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        # Always persist the AE sidecar so a loaded hybrid is self-contained,
        # even when the AE object was shared with a standalone autoencoder model.
        ae_path = str(p.with_suffix(".ae.pt")) if self.autoencoder is not None else None
        if ae_path:
            self.autoencoder.save(ae_path)
        joblib.dump(
            {"iforest": self.iforest_, "n_estimators": self.n_estimators,
             "contamination": self.contamination, "seed": self.seed,
             "ae_path": ae_path},
            path,
        )

    @staticmethod
    def load(path: str, autoencoder: AutoencoderModel | None = None
             ) -> "HybridAEIsolationForest":
        """Load a hybrid model; supply the AE or rely on the saved sidecar."""
        import joblib

        payload = joblib.load(path)
        ae = autoencoder
        if ae is None and payload.get("ae_path"):
            ae = AutoencoderModel.load(payload["ae_path"])
        model = HybridAEIsolationForest(
            autoencoder=ae, n_estimators=payload["n_estimators"],
            contamination=payload["contamination"], seed=payload["seed"],
        )
        model.iforest_ = payload["iforest"]
        return model
