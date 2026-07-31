#!/usr/bin/env python3
"""5-fold time-series CV: D12 MLP (3-arch ensemble) vs D2 production.

Same harness as cv_5fold_d13_vs_d2.py. Train each MLP architecture
ONCE on 2019-2024, average their iso-calibrated predictions per fold,
then fit α/γ on the cal portion and evaluate on test.
"""
from __future__ import annotations
import sys
import time
from pathlib import Path

import catboost as cb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev
import train_artifact as ta

EPS = 1e-9
CAP = 0.90
SEED = 42
DEVICE = "cpu"
N_FOLDS = 5

ARCHS = [
    ([128, 64, 32], 0.20),
    ([256, 128, 64], 0.25),
    ([64, 32], 0.10),
]


class MLP(nn.Module):
    def __init__(self, n_in, hidden, dropout):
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


def _pnl(thr, trap, p, pm, y, min_fill=0.05):
    edge = p - pm
    bet = np.abs(edge) >= thr
    if trap:
        bet &= ~((np.abs(edge) >= trap[0]) & (np.abs(edge) < trap[1]))
    if bet.sum() == 0:
        return 0, 0.0, 0.0
    side_h = edge > 0
    fill = np.clip(np.where(side_h[bet], pm[bet], 1 - pm[bet]),
                       min_fill, 1 - min_fill)
    won = np.where(side_h[bet], y[bet] == 1, y[bet] == 0)
    pnl = np.where(won, 1.0 / fill - 1, -1)
    return int(bet.sum()), float(won.mean()), float(pnl.sum() / bet.sum())


def _train_mlp(X_train_s, y_train, hidden, dropout, seed):
    """Train one MLP with internal 10% ES split. Returns trained model."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X_train_s))
    n_es = len(X_train_s) // 10
    es_idx_np = perm[:n_es]; tr_idx_np = perm[n_es:]
    Xtr = torch.tensor(X_train_s[tr_idx_np], dtype=torch.float32, device=DEVICE)
    ytr = torch.tensor(y_train[tr_idx_np], dtype=torch.float32, device=DEVICE)
    Xes = torch.tensor(X_train_s[es_idx_np], dtype=torch.float32, device=DEVICE)
    yes = torch.tensor(y_train[es_idx_np], dtype=torch.float32, device=DEVICE)

    model = MLP(X_train_s.shape[1], hidden, dropout).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    bce = nn.BCEWithLogitsLoss()
    best_es = float("inf"); best_state = None; bad = 0
    batch_size = 256
    for epoch in range(200):
        model.train()
        permb = torch.randperm(len(tr_idx_np), device=DEVICE)
        for bi in range(0, len(tr_idx_np), batch_size):
            ix = permb[bi:bi+batch_size]
            loss = bce(model(Xtr[ix]), ytr[ix])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            es_loss = bce(model(Xes), yes).item()
        if es_loss < best_es - 1e-4:
            best_es = es_loss; bad = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 15: break
    model.load_state_dict(best_state)
    return model


def main() -> int:
    print(f"[D12 CV] device={DEVICE}", file=sys.stderr)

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

    X_tr = train[feats].fillna(0).astype(float).values
    y_tr = train["y"].values
    X_v = val[feats].fillna(0).astype(float).values
    y_val = val["y"].values
    pm = val["pm_p"].clip(EPS, 1 - EPS).values
    print(f"  train n={len(X_tr)}  val n={len(X_v)}  feats={len(feats)}",
          file=sys.stderr)

    # Standardize using TRAIN stats (no leakage)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_v_s = scaler.transform(X_v)
    Xv_t = torch.tensor(X_v_s, dtype=torch.float32, device=DEVICE)

    # Train all 3 MLPs ONCE
    val_preds_per_arch = []
    print(f"\n  training 3 MLP architectures ...", file=sys.stderr)
    for ai, (hidden, dropout) in enumerate(ARCHS):
        t0 = time.time()
        model = _train_mlp(X_tr_s, y_tr, hidden, dropout, SEED + ai)
        model.eval()
        with torch.no_grad():
            p_v = torch.sigmoid(model(Xv_t)).cpu().numpy()
        val_preds_per_arch.append(p_v)
        print(f"    [{ai+1}/{len(ARCHS)}] hidden={hidden}  drop={dropout}  "
              f"in {time.time()-t0:.1f}s  AUC raw={roc_auc_score(y_val, p_v):.4f}",
              file=sys.stderr)

    # D12's raw prediction = mean across 3 architectures
    p_d12_raw = np.mean(val_preds_per_arch, axis=0)

    # Train D2 CatBoost ONCE
    print(f"\n  training D2 CatBoost ...", file=sys.stderr)
    clf_d2 = cb.CatBoostClassifier(iterations=50, depth=3, learning_rate=0.05,
                                          l2_leaf_reg=3, verbose=False,
                                          random_seed=SEED)
    clf_d2.fit(X_tr, y_tr)
    p_d2_raw = clf_d2.predict_proba(X_v)[:, 1]

    # 5-fold splits
    n_val = len(val)
    fold_size = n_val // N_FOLDS
    folds = []
    for i in range(N_FOLDS):
        lo = i * fold_size
        hi = (i + 1) * fold_size if i < N_FOLDS - 1 else n_val
        folds.append((lo, hi))
    print(f"\n  5-fold splits:", file=sys.stderr)
    for i, (lo, hi) in enumerate(folds):
        print(f"    fold {i+1}: rows {lo}..{hi}  "
              f"dates {val['game_date'].iloc[lo].date()}..{val['game_date'].iloc[hi-1].date()}",
              file=sys.stderr)

    print(f"\n=== 5-FOLD CV: D12 vs D2 ===\n", file=sys.stderr)
    print(f"  fold  n_test  D2 AUC   D12 AUC   D2 PnL/$  D12 PnL/$    Δ",
          file=sys.stderr)
    stacked_b_d2 = np.empty(n_val)
    stacked_b_d12 = np.empty(n_val)
    fold_results = []
    for fi, (lo, hi) in enumerate(folds):
        test_idx = np.arange(lo, hi)
        cal_idx = np.concatenate([np.arange(0, lo), np.arange(hi, n_val)])
        # D2 iso + α/γ
        iso_d2 = IsotonicRegression(out_of_bounds="clip").fit(
            p_d2_raw[cal_idx], y_val[cal_idx])
        d2_test_iso = np.clip(iso_d2.predict(p_d2_raw[test_idx]),
                                 1 - CAP, CAP)
        d2_cal_iso = np.clip(iso_d2.predict(p_d2_raw[cal_idx]),
                                1 - CAP, CAP)
        a_d2, g_d2, _, _ = ev.fit_alpha_gamma(d2_cal_iso, pm[cal_idx],
                                                    y_val[cal_idx], n_bootstrap=80)
        b_d2_test = expit(a_d2 * logit(np.clip(d2_test_iso, EPS, 1 - EPS))
                             + g_d2 * logit(pm[test_idx]))
        stacked_b_d2[test_idx] = b_d2_test
        # D12 iso + α/γ
        iso_d12 = IsotonicRegression(out_of_bounds="clip").fit(
            p_d12_raw[cal_idx], y_val[cal_idx])
        d12_test_iso = np.clip(iso_d12.predict(p_d12_raw[test_idx]),
                                  1 - CAP, CAP)
        d12_cal_iso = np.clip(iso_d12.predict(p_d12_raw[cal_idx]),
                                 1 - CAP, CAP)
        a_12, g_12, _, _ = ev.fit_alpha_gamma(d12_cal_iso, pm[cal_idx],
                                                    y_val[cal_idx], n_bootstrap=80)
        b_12_test = expit(a_12 * logit(np.clip(d12_test_iso, EPS, 1 - EPS))
                              + g_12 * logit(pm[test_idx]))
        stacked_b_d12[test_idx] = b_12_test
        # Per-fold metrics
        auc_d2 = roc_auc_score(y_val[test_idx], b_d2_test)
        auc_12 = roc_auc_score(y_val[test_idx], b_12_test)
        _, _, p_d2_v = _pnl(0.02, (0.06, 0.08), b_d2_test, pm[test_idx],
                                y_val[test_idx])
        _, _, p_12_v = _pnl(0.02, (0.06, 0.08), b_12_test, pm[test_idx],
                                  y_val[test_idx])
        delta = p_12_v - p_d2_v
        fold_results.append({"fold": fi + 1,
                                 "auc_d2": auc_d2, "auc_d12": auc_12,
                                 "pnl_d2": p_d2_v, "pnl_d12": p_12_v,
                                 "delta": delta,
                                 "alpha_d12": a_12, "gamma_d12": g_12})
        print(f"  {fi+1:>4d}  {len(test_idx):>6d}  "
              f"{auc_d2:>6.4f}  {auc_12:>7.4f}   "
              f"{p_d2_v:>+8.3f}  {p_12_v:>+9.3f}  {delta:>+7.3f}",
              file=sys.stderr)

    # Stacked
    print(f"\n=== STACKED TEST SET (n={n_val}) ===", file=sys.stderr)
    auc_st_d2 = roc_auc_score(y_val, stacked_b_d2)
    auc_st_12 = roc_auc_score(y_val, stacked_b_d12)
    ll_st_d2 = log_loss(y_val, np.clip(stacked_b_d2, EPS, 1 - EPS))
    ll_st_12 = log_loss(y_val, np.clip(stacked_b_d12, EPS, 1 - EPS))
    print(f"  AUC blend:    D2 {auc_st_d2:.4f}  D12 {auc_st_12:.4f}  "
          f"Δ {auc_st_12 - auc_st_d2:+.4f}", file=sys.stderr)
    print(f"  log-loss:     D2 {ll_st_d2:.4f}  D12 {ll_st_12:.4f}  "
          f"Δ {ll_st_12 - ll_st_d2:+.4f}", file=sys.stderr)

    # PnL sweep on stacked
    print(f"\n  PnL/$ sweep on stacked OOS predictions:", file=sys.stderr)
    for thr in [0.02, 0.04, 0.06, 0.10, 0.15]:
        n_d2, _, p_d2_v = _pnl(thr, (0.06, 0.08), stacked_b_d2, pm, y_val)
        n_12, _, p_12_v = _pnl(thr, (0.06, 0.08), stacked_b_d12, pm, y_val)
        print(f"    thr={thr:.2f}  D2 n={n_d2} PnL/$={p_d2_v:+.3f}  "
              f"D12 n={n_12} PnL/$={p_12_v:+.3f}  Δ={p_12_v-p_d2_v:+.3f}",
              file=sys.stderr)

    # Bootstrap CI on Δ-logloss
    rng = np.random.default_rng(SEED)
    deltas = np.empty(2000)
    for i in range(2000):
        idx = rng.integers(0, n_val, n_val)
        deltas[i] = (log_loss(y_val[idx], stacked_b_d2[idx])
                       - log_loss(y_val[idx], stacked_b_d12[idx]))
    lo_ci, hi_ci = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    p_d12_better = float((deltas > 0).mean())
    print(f"\n  Bootstrap Δ-logloss (D2-D12, +ve = D12 better):",
          file=sys.stderr)
    print(f"    95% CI: [{lo_ci:+.5f}, {hi_ci:+.5f}]   "
          f"P(D12 < D2): {p_d12_better:.3f}", file=sys.stderr)

    pnl_wins = sum(1 for r in fold_results if r["delta"] > 0)
    auc_wins = sum(1 for r in fold_results if r["auc_d12"] > r["auc_d2"])
    print(f"\n  Fold wins vs D2:  PnL/$ {pnl_wins}/{N_FOLDS}  "
          f"AUC {auc_wins}/{N_FOLDS}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
