"""Sklearn-compatible 3-architecture MLP ensemble for MLB variant D12.

Designed to drop into the existing artifact format (`model` slot in
train_artifact bundle) so predict_today.py treats it the same as a
CatBoost classifier — both expose `predict_proba(X)`.

Why: D12 trained as a 3-arch mini-ensemble (hidden=[128,64,32], [256,128,64],
[64,32]). Each arch is a fresh MLP with different capacity. Predictions
are averaged across the three for variance reduction.

Persisted via pickle: the wrapper instance contains the StandardScaler
stats + a list of torch state_dicts. At load time, we reconstruct the
MLPs and load their weights. This avoids pickling whole torch modules
(brittle across PyTorch versions).
"""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class _MLP(nn.Module):
    def __init__(self, n_in: int, hidden: Sequence[int], dropout: float):
        super().__init__()
        layers = []
        prev = n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class MLPEnsemble:
    """Sklearn-shape wrapper around N PyTorch MLP architectures.

    fit(X, y) trains each MLP with internal 10% early-stopping split.
    predict_proba(X) returns (n_samples, 2) probabilities (averaged
    across base models).

    Pickling preserves the state_dict bytes (via __getstate__/__setstate__)
    so the bundle can travel via pickle without needing torch.save sidecar
    files. Reconstruction rebuilds the modules at load time.
    """

    DEFAULT_ARCHS = (
        ([128, 64, 32], 0.20),
        ([256, 128, 64], 0.25),
        ([64, 32], 0.10),
    )

    def __init__(self, archs=None, lr: float = 1e-3,
                  weight_decay: float = 1e-5,
                  max_epochs: int = 200, patience: int = 15,
                  batch_size: int = 256, seed: int = 42,
                  device: str = "cpu"):
        self.archs = list(archs) if archs is not None else list(self.DEFAULT_ARCHS)
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.seed = seed
        self.device = device
        self.n_features_: int | None = None
        self.scaler_mean_: np.ndarray | None = None
        self.scaler_std_: np.ndarray | None = None
        self._state_dicts: list[dict] = []
        # Lazy-built modules; rebuilt on demand
        self._models: list[_MLP] | None = None

    # ---- pickle support: only carry state_dict bytes ----

    def __getstate__(self) -> dict:
        # If models are live, snapshot their state_dicts before pickling
        if self._models is not None:
            self._state_dicts = [{k: v.cpu().clone()
                                       for k, v in m.state_dict().items()}
                                       for m in self._models]
        d = dict(self.__dict__)
        d["_models"] = None  # don't pickle live modules
        return d

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._models = None  # rebuild on first predict call

    def _build_models(self) -> None:
        """(Re)build modules from stored state_dicts."""
        if self.n_features_ is None:
            raise RuntimeError("Ensemble not yet fit — call fit() first")
        self._models = []
        for (hidden, dropout), sd in zip(self.archs, self._state_dicts):
            m = _MLP(self.n_features_, hidden, dropout).to(self.device)
            m.load_state_dict(sd)
            m.eval()
            self._models.append(m)

    # ---- sklearn API ----

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float32)
        self.n_features_ = X.shape[1]
        # Standardize using train stats
        self.scaler_mean_ = X.mean(axis=0)
        self.scaler_std_ = X.std(axis=0)
        # Avoid divide-by-zero on constant features
        self.scaler_std_ = np.where(self.scaler_std_ > 1e-8,
                                            self.scaler_std_, 1.0)
        X_s = (X - self.scaler_mean_) / self.scaler_std_

        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(len(X_s))
        n_es = len(X_s) // 10
        es_idx = perm[:n_es]; tr_idx = perm[n_es:]

        Xtr = torch.tensor(X_s[tr_idx], dtype=torch.float32, device=self.device)
        ytr = torch.tensor(y[tr_idx], dtype=torch.float32, device=self.device)
        Xes = torch.tensor(X_s[es_idx], dtype=torch.float32, device=self.device)
        yes = torch.tensor(y[es_idx], dtype=torch.float32, device=self.device)

        self._state_dicts = []
        self._models = []
        bce = nn.BCEWithLogitsLoss()
        for ai, (hidden, dropout) in enumerate(self.archs):
            torch.manual_seed(self.seed + ai)
            model = _MLP(self.n_features_, hidden, dropout).to(self.device)
            opt = optim.Adam(model.parameters(), lr=self.lr,
                              weight_decay=self.weight_decay)
            best = float("inf"); best_state = None; bad = 0
            for epoch in range(self.max_epochs):
                model.train()
                permb = torch.randperm(len(tr_idx), device=self.device)
                for bi in range(0, len(tr_idx), self.batch_size):
                    ix = permb[bi:bi + self.batch_size]
                    loss = bce(model(Xtr[ix]), ytr[ix])
                    opt.zero_grad(); loss.backward(); opt.step()
                model.eval()
                with torch.no_grad():
                    es_loss = bce(model(Xes), yes).item()
                if es_loss < best - 1e-4:
                    best = es_loss; bad = 0
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
            model.load_state_dict(best_state); model.eval()
            self._models.append(model)
            self._state_dicts.append({k: v.cpu().clone()
                                            for k, v in best_state.items()})
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._models is None:
            self._build_models()
        X = np.asarray(X, dtype=np.float64)
        X_s = (X - self.scaler_mean_) / self.scaler_std_
        # Replace any NaN that survived (Statcast occasionally has them)
        X_s = np.nan_to_num(X_s, nan=0.0, posinf=0.0, neginf=0.0)
        Xt = torch.tensor(X_s, dtype=torch.float32, device=self.device)
        preds = []
        with torch.no_grad():
            for m in self._models:
                preds.append(torch.sigmoid(m(Xt)).cpu().numpy())
        p = np.mean(preds, axis=0)
        return np.column_stack([1 - p, p])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
