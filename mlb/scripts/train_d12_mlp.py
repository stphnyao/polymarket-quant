#!/usr/bin/env python3
"""D12: MLP on D2's 93 features.

Same train slice (2019-2024), same val (2025-2026 PM-covered),
same iso + α/γ + blend pipeline as D2. Just swap CatBoost → MLP.

Architecture: [n_feats] → 128 → 64 → 32 → 1 (sigmoid).
Adam, BCE loss, early stopping on a 10% slice of train.

Output:
    data/historical/artifact_D12_mlp.pkl  (model + iso + α/γ)
    data/historical/predictions_d12.parquet
"""
from __future__ import annotations
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev
import train_artifact as ta

EPS = 1e-9
CAP = 0.90
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class MLP(nn.Module):
    def __init__(self, n_in: int, hidden: list[int] = [128, 64, 32],
                  dropout: float = 0.2):
        super().__init__()
        layers = []
        prev = n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, 1)]
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x).squeeze(-1)


def main() -> int:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"[D12 MLP] device={DEVICE}", file=sys.stderr)

    g = ev._prep_dataframe()
    g = ta._merge_career_splits(g.copy(), n_pa_threshold=1500)
    cfg = ta.VARIANTS["D2"]
    feats = ev.get_features(**cfg["feature_kwargs"]) + cfg["extra_features"]
    train_seasons = cfg.get("train_seasons", range(2019, 2025))

    train = g[g["season"].isin(train_seasons)].dropna(
        subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
    train["y"] = (train["rs"] > train["ra"]).astype(int)
    val = g[g["pm_p"].notna()].dropna(subset=["rolling_rs", "rolling_ra"]).copy()
    val["y"] = (val["rs"] > val["ra"]).astype(int)
    val = val.sort_values(["game_date", "gamePk"]).reset_index(drop=True)

    X_train = train[feats].fillna(0).astype(float).values
    y_train = train["y"].values
    X_val = val[feats].fillna(0).astype(float).values
    y_val = val["y"].values
    pm = val["pm_p"].clip(EPS, 1 - EPS).values
    print(f"  train n={len(X_train)}  val n={len(X_val)}  feats={len(feats)}",
          file=sys.stderr)

    # Standardize using TRAIN-ONLY stats
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    # Hold out 10% of train as internal validation for early stopping
    rng = np.random.default_rng(SEED)
    idx_perm = rng.permutation(len(X_train_s))
    n_es = len(X_train_s) // 10
    es_idx = idx_perm[:n_es]
    tr_idx = idx_perm[n_es:]
    Xtr = torch.tensor(X_train_s[tr_idx], dtype=torch.float32, device=DEVICE)
    ytr = torch.tensor(y_train[tr_idx], dtype=torch.float32, device=DEVICE)
    Xes = torch.tensor(X_train_s[es_idx], dtype=torch.float32, device=DEVICE)
    yes = torch.tensor(y_train[es_idx], dtype=torch.float32, device=DEVICE)
    Xv_t = torch.tensor(X_val_s, dtype=torch.float32, device=DEVICE)

    # Try a few architectures + average them (mini-ensemble for stability)
    archs = [
        ([128, 64, 32], 0.20),
        ([256, 128, 64], 0.25),
        ([64, 32], 0.10),
    ]
    val_preds_per_arch = []
    for ai, (hidden, dropout) in enumerate(archs):
        print(f"\n  [{ai+1}/{len(archs)}] arch hidden={hidden}  drop={dropout}",
              file=sys.stderr)
        torch.manual_seed(SEED + ai)
        model = MLP(X_train_s.shape[1], hidden=hidden, dropout=dropout).to(DEVICE)
        opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
        bce = nn.BCEWithLogitsLoss()
        best_es_loss = float("inf")
        best_state = None
        patience = 15
        bad = 0
        t0 = time.time()
        batch_size = 256
        n_batches = (len(tr_idx) + batch_size - 1) // batch_size
        for epoch in range(200):
            model.train()
            perm = torch.randperm(len(tr_idx), device=DEVICE)
            losses = []
            for bi in range(n_batches):
                ix = perm[bi * batch_size:(bi + 1) * batch_size]
                logits = model(Xtr[ix])
                loss = bce(logits, ytr[ix])
                opt.zero_grad(); loss.backward(); opt.step()
                losses.append(loss.item())
            # ES check
            model.eval()
            with torch.no_grad():
                logits_es = model(Xes)
                es_loss = bce(logits_es, yes).item()
            if es_loss < best_es_loss - 1e-4:
                best_es_loss = es_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
        # Restore best
        model.load_state_dict(best_state)
        elapsed = time.time() - t0
        print(f"    trained in {elapsed:.1f}s ({epoch+1} epochs)  "
              f"best ES loss = {best_es_loss:.4f}", file=sys.stderr)
        model.eval()
        with torch.no_grad():
            p_v = torch.sigmoid(model(Xv_t)).cpu().numpy()
        val_preds_per_arch.append(p_v)
        print(f"    val AUC raw = {roc_auc_score(y_val, p_v):.4f}",
              file=sys.stderr)

    # Mini-ensemble: average across architectures
    p_raw = np.mean(val_preds_per_arch, axis=0)

    # iso + α/γ
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_raw, y_val)
    p_iso = np.clip(iso.predict(p_raw), 1 - CAP, CAP)
    a, gm, a_lo, a_hi = ev.fit_alpha_gamma(p_iso, pm, y_val, n_bootstrap=200)
    p_blend = expit(a * logit(np.clip(p_iso, EPS, 1 - EPS))
                       + gm * logit(pm))

    print(f"\n=== D12 MLP (3-arch ensemble) on val ===")
    print(f"  α = {a:+.3f}  γ = {gm:+.3f}  CI [{a_lo:+.3f}, {a_hi:+.3f}]")
    print(f"  AUC raw    = {roc_auc_score(y_val, p_raw):.4f}")
    print(f"  AUC iso    = {roc_auc_score(y_val, p_iso):.4f}")
    print(f"  AUC blend  = {roc_auc_score(y_val, p_blend):.4f}")
    print(f"  Brier blend = {brier_score_loss(y_val, p_blend):.4f}")
    print(f"  logloss blend = {log_loss(y_val, p_blend):.4f}")
    print(f"  market logloss = {log_loss(y_val, pm):.4f}")

    # Compare to D2 on same val
    art_d2 = pickle.load(open(DATA / "artifact_D2.pkl", "rb"))
    X_d2 = val[art_d2["feature_set"]].fillna(0).astype(float).values
    p_d2_raw = art_d2["model"].predict_proba(X_d2)[:, 1]
    p_d2_iso = np.clip(art_d2["iso"].predict(p_d2_raw),
                          1 - art_d2["cap"], art_d2["cap"])
    p_d2_blend = expit(art_d2["alpha"] * logit(np.clip(p_d2_iso, EPS, 1 - EPS))
                          + art_d2["gamma"] * logit(pm))
    print(f"\n  vs D2 production:")
    print(f"    AUC blend:   D2 {roc_auc_score(y_val, p_d2_blend):.4f}  "
          f"D12 {roc_auc_score(y_val, p_blend):.4f}  "
          f"Δ {roc_auc_score(y_val, p_blend)-roc_auc_score(y_val, p_d2_blend):+.4f}")
    print(f"    logloss:     D2 {log_loss(y_val, p_d2_blend):.4f}  "
          f"D12 {log_loss(y_val, p_blend):.4f}  "
          f"Δ {log_loss(y_val, p_blend)-log_loss(y_val, p_d2_blend):+.4f}")

    # Bootstrap CI on (D2 - D12) log-loss
    rng = np.random.default_rng(SEED)
    deltas = np.empty(2000)
    for i in range(2000):
        idx = rng.integers(0, len(y_val), len(y_val))
        deltas[i] = log_loss(y_val[idx], p_d2_blend[idx]) - log_loss(y_val[idx], p_blend[idx])
    lo, hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    p_better = float((deltas > 0).mean())
    print(f"    Bootstrap Δ-logloss CI: [{lo:+.5f}, {hi:+.5f}]  "
          f"P(D12 < D2): {p_better:.3f}")

    # PnL/$
    def pnl(thr, trap, p, pm, y):
        edge = p - pm
        bet = (np.abs(edge) >= thr) & ~((np.abs(edge) >= trap[0]) & (np.abs(edge) < trap[1]))
        if bet.sum() == 0: return 0, 0.0, 0.0
        side_h = edge > 0
        fill = np.where(side_h[bet], pm[bet], 1 - pm[bet])
        won = np.where(side_h[bet], y[bet] == 1, y[bet] == 0)
        pnl_arr = np.where(won, 1.0 / fill - 1, -1)
        return int(bet.sum()), float(won.mean()), float(pnl_arr.sum() / bet.sum())

    print(f"\n  PnL/$ sweep:")
    print(f"  {'thr':>5s}  {'D2 PnL/$':>9s}  {'D12 PnL/$':>10s}  {'Δ':>7s}")
    for thr in [0.02, 0.04, 0.06, 0.10, 0.15]:
        _, _, p_d2_v = pnl(thr, (0.06, 0.08), p_d2_blend, pm, y_val)
        _, _, p_v = pnl(thr, (0.06, 0.08), p_blend, pm, y_val)
        print(f"  {thr:>5.2f}  {p_d2_v:>+9.3f}  {p_v:>+10.3f}  "
              f"{p_v-p_d2_v:>+7.3f}")

    # Save predictions
    out = val[["gamePk", "game_date", "season", "y", "pm_p"]].copy()
    out["p_d12_raw"] = p_raw
    out["p_d12_iso"] = p_iso
    out["p_d12_blend"] = p_blend
    out_path = DATA / "predictions_d12.parquet"
    out.to_parquet(out_path, index=False)
    print(f"\nwrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
