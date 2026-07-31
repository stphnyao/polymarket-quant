#!/usr/bin/env python3
"""5-fold time-series CV: D13 GRU vs D2 production.

Strict OOS test — same harness that killed D1 in May 2026.

Pipeline:
  1. Train GRU ONCE on 2019-2024 (no PM data exists in this period)
  2. Train D2 CatBoost ONCE on the same slice
  3. Get full-val predictions from both
  4. Split val into 5 contiguous date chunks
  5. For each fold:
     - cal slice = the OTHER 4 chunks
     - test slice = THIS chunk
     - fit iso + α/γ on cal_slice (per model, separately)
     - eval on test_slice
  6. Aggregate stacked predictions across all 5 test folds

Reports:
  - per-fold AUC + PnL/$ vs D2
  - stacked AUC + log-loss + PnL/$
  - bootstrap CI on Δ-logloss vs D2
  - fold-by-fold win count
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

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev
import train_artifact as ta

EPS = 1e-9
CAP = 0.90
SEED = 42
DEVICE = "cpu"
SEQ_LEN = 20
SEQ_FEATS = 6
N_FOLDS = 5


class TeamFormGRU(nn.Module):
    def __init__(self, n_feats=SEQ_FEATS, hidden=32, mlp_hidden=32):
        super().__init__()
        self.rnn = nn.GRU(n_feats, hidden, batch_first=True, num_layers=1)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, mlp_hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(mlp_hidden, 1),
        )
    def forward(self, h, a):
        _, hh = self.rnn(h); _, ha = self.rnn(a)
        return self.head(torch.cat([hh[-1], ha[-1]], dim=-1)).squeeze(-1)


def _build_team_sequences(g):
    g = g.sort_values(["team_id", "game_date", "gamePk"]).reset_index(drop=True)
    g["won"] = (g["rs"] > g["ra"]).astype(int)
    g["run_diff"] = g["rs"] - g["ra"]
    seq_dict = {}
    for tid, sub in g.groupby("team_id"):
        sub = sub.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
        feats = sub[["rs", "ra", "run_diff", "won", "rest_days",
                       "opp_quality"]].fillna(0).values.astype(np.float32)
        for i, gpk in enumerate(sub["gamePk"].values):
            if i == 0:
                seq = np.zeros((SEQ_LEN, SEQ_FEATS), dtype=np.float32)
            else:
                lo = max(0, i - SEQ_LEN)
                hist = feats[lo:i]
                if len(hist) < SEQ_LEN:
                    pad = np.zeros((SEQ_LEN - len(hist), SEQ_FEATS),
                                       dtype=np.float32)
                    seq = np.concatenate([pad, hist], axis=0)
                else:
                    seq = hist
            seq_dict[(int(tid), int(gpk))] = seq
    return seq_dict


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


def main() -> int:
    torch.manual_seed(SEED); np.random.seed(SEED)
    print(f"[D13 CV] device={DEVICE}", file=sys.stderr)

    # ---- Set up sequences (same as train_d13_lstm.py) ----
    g_all = pd.read_parquet(DATA / "features.parquet",
                                columns=["gamePk", "team_id", "opp_id",
                                         "season", "is_home", "rs", "ra",
                                         "game_date", "rest_days",
                                         "prev_pythag_winpct",
                                         "opp_prev_pythag_winpct",
                                         "rolling_rs", "rolling_ra"])
    g_all["game_date"] = pd.to_datetime(g_all["game_date"])
    g_all["opp_quality"] = g_all["opp_prev_pythag_winpct"].fillna(0.5)
    print(f"  building team sequences ...", file=sys.stderr)
    seq_dict = _build_team_sequences(g_all)

    home = g_all[g_all["is_home"] == 1].copy()
    home["y"] = (home["rs"] > home["ra"]).astype(int)
    g_pm = ev._prep_dataframe()
    home = home.merge(g_pm[["gamePk", "pm_p"]], on="gamePk", how="left")
    home = home.dropna(subset=["rolling_rs", "rolling_ra"]).copy()
    home = home.sort_values(["game_date", "gamePk"]).reset_index(drop=True)

    train_seasons = list(range(2019, 2025))
    train = home[home["season"].isin(train_seasons)].dropna(
        subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
    val = home[home["pm_p"].notna()].drop_duplicates("gamePk").copy()
    val = val.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    print(f"  train n={len(train)}  val n={len(val)}", file=sys.stderr)

    def make_seq(df):
        h, a, ys, gpks = [], [], [], []
        for r in df.itertuples(index=False):
            gpk = int(r.gamePk)
            hp = seq_dict.get((int(r.team_id), gpk))
            ap = seq_dict.get((int(r.opp_id), gpk))
            if hp is None or ap is None: continue
            h.append(hp); a.append(ap)
            ys.append(int(r.y)); gpks.append(gpk)
        return np.stack(h), np.stack(a), np.array(ys), np.array(gpks)

    h_tr, a_tr, y_tr, _ = make_seq(train)
    h_v, a_v, y_v, gpks_v = make_seq(val)
    # Standardize per train
    mean = h_tr.reshape(-1, SEQ_FEATS).mean(axis=0)
    std = h_tr.reshape(-1, SEQ_FEATS).std(axis=0) + EPS
    h_tr = (h_tr - mean) / std
    a_tr = (a_tr - mean) / std
    h_v = (h_v - mean) / std
    a_v = (a_v - mean) / std

    # Align val rows by gpks_v
    val_aligned = val.set_index("gamePk").loc[gpks_v].reset_index()
    pm = val_aligned["pm_p"].clip(EPS, 1 - EPS).values
    y_val = val_aligned["y"].values
    print(f"  aligned val n={len(val_aligned)}", file=sys.stderr)

    Xh_tr = torch.tensor(h_tr, dtype=torch.float32, device=DEVICE)
    Xa_tr = torch.tensor(a_tr, dtype=torch.float32, device=DEVICE)
    yT_tr = torch.tensor(y_tr, dtype=torch.float32, device=DEVICE)
    Xh_v = torch.tensor(h_v, dtype=torch.float32, device=DEVICE)
    Xa_v = torch.tensor(a_v, dtype=torch.float32, device=DEVICE)

    # ---- Train D13 GRU ONCE (with 10% ES split from train) ----
    print(f"\n  training D13 GRU ...", file=sys.stderr)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(y_tr))
    n_es = len(y_tr) // 10
    es_idx_np = perm[:n_es]; tr_idx_np = perm[n_es:]
    es_idx = torch.tensor(es_idx_np, dtype=torch.long, device=DEVICE)
    model = TeamFormGRU().to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    bce = nn.BCEWithLogitsLoss()
    best_es_loss = float("inf"); best_state = None; bad = 0
    bs = 256
    t0 = time.time()
    for epoch in range(80):
        model.train()
        permb = rng.permutation(len(tr_idx_np))
        for bi in range(0, len(tr_idx_np), bs):
            ix_np = tr_idx_np[permb[bi:bi+bs]]
            ix = torch.tensor(ix_np, dtype=torch.long, device=DEVICE)
            loss = bce(model(Xh_tr[ix], Xa_tr[ix]), yT_tr[ix])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            es_loss = bce(model(Xh_tr[es_idx], Xa_tr[es_idx]),
                            yT_tr[es_idx]).item()
        if es_loss < best_es_loss - 1e-4:
            best_es_loss = es_loss; bad = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 10: break
    model.load_state_dict(best_state)
    print(f"  trained in {time.time()-t0:.1f}s ({epoch+1} epochs)",
          file=sys.stderr)

    # Predict GRU on full val
    model.eval()
    with torch.no_grad():
        p_d13_raw = torch.sigmoid(model(Xh_v, Xa_v)).cpu().numpy()

    # ---- Train D2 CatBoost ONCE on same slice ----
    print(f"  training D2 CatBoost ...", file=sys.stderr)
    g = ev._prep_dataframe()
    g = ta._merge_career_splits(g.copy(), n_pa_threshold=1500)
    cfg = ta.VARIANTS["D2"]
    feats_d2 = ev.get_features(**cfg["feature_kwargs"]) + cfg["extra_features"]
    train_d2 = g[g["season"].isin(train_seasons)].dropna(
        subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
    train_d2["y"] = (train_d2["rs"] > train_d2["ra"]).astype(int)
    val_d2 = g[g["pm_p"].notna()].dropna(
        subset=["rolling_rs", "rolling_ra"]).copy()
    val_d2["y"] = (val_d2["rs"] > val_d2["ra"]).astype(int)
    val_d2 = val_d2.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    clf_d2 = cb.CatBoostClassifier(iterations=50, depth=3, learning_rate=0.05,
                                          l2_leaf_reg=3, verbose=False,
                                          random_seed=SEED)
    clf_d2.fit(train_d2[feats_d2].fillna(0).values, train_d2["y"].values)
    # Align D2's val rows to D13's gpks_v order
    val_d2_aligned = val_d2.set_index("gamePk").loc[gpks_v].reset_index()
    p_d2_raw = clf_d2.predict_proba(
        val_d2_aligned[feats_d2].fillna(0).values)[:, 1]

    # ---- 5-fold time-series CV ----
    n_val = len(gpks_v)
    fold_size = n_val // N_FOLDS
    folds = []
    for i in range(N_FOLDS):
        lo = i * fold_size
        hi = (i + 1) * fold_size if i < N_FOLDS - 1 else n_val
        folds.append((lo, hi))
    print(f"\n  5-fold splits:", file=sys.stderr)
    for i, (lo, hi) in enumerate(folds):
        print(f"    fold {i+1}: rows {lo}..{hi}  "
              f"dates {val_aligned['game_date'].iloc[lo].date()}..{val_aligned['game_date'].iloc[hi-1].date()}",
              file=sys.stderr)

    print(f"\n=== 5-FOLD CV: D13 vs D2 ===\n", file=sys.stderr)
    print(f"  fold  n_test  D2 AUC   D13 AUC   D2 PnL/$  D13 PnL/$  Δ",
          file=sys.stderr)
    stacked_b_d2 = np.empty(n_val)
    stacked_b_d13 = np.empty(n_val)
    fold_results = []
    for fi, (lo, hi) in enumerate(folds):
        test_idx = np.arange(lo, hi)
        cal_idx = np.concatenate([np.arange(0, lo), np.arange(hi, n_val)])
        # Fit iso on cal portion for each model
        iso_d2 = IsotonicRegression(out_of_bounds="clip").fit(
            p_d2_raw[cal_idx], y_val[cal_idx])
        iso_d13 = IsotonicRegression(out_of_bounds="clip").fit(
            p_d13_raw[cal_idx], y_val[cal_idx])
        # Predict iso on test + cal
        d2_test_iso = np.clip(iso_d2.predict(p_d2_raw[test_idx]),
                                 1 - CAP, CAP)
        d2_cal_iso = np.clip(iso_d2.predict(p_d2_raw[cal_idx]),
                                1 - CAP, CAP)
        d13_test_iso = np.clip(iso_d13.predict(p_d13_raw[test_idx]),
                                  1 - CAP, CAP)
        d13_cal_iso = np.clip(iso_d13.predict(p_d13_raw[cal_idx]),
                                 1 - CAP, CAP)
        # Fit α/γ on cal
        a_d2, g_d2, _, _ = ev.fit_alpha_gamma(d2_cal_iso, pm[cal_idx],
                                                    y_val[cal_idx], n_bootstrap=80)
        a_13, g_13, _, _ = ev.fit_alpha_gamma(d13_cal_iso, pm[cal_idx],
                                                    y_val[cal_idx], n_bootstrap=80)
        # Apply blend on test
        b_d2_test = expit(a_d2 * logit(np.clip(d2_test_iso, EPS, 1 - EPS))
                             + g_d2 * logit(pm[test_idx]))
        b_13_test = expit(a_13 * logit(np.clip(d13_test_iso, EPS, 1 - EPS))
                              + g_13 * logit(pm[test_idx]))
        stacked_b_d2[test_idx] = b_d2_test
        stacked_b_d13[test_idx] = b_13_test
        # Per-fold metrics
        auc_d2 = roc_auc_score(y_val[test_idx], b_d2_test)
        auc_13 = roc_auc_score(y_val[test_idx], b_13_test)
        _, _, p_d2_v = _pnl(0.02, (0.06, 0.08), b_d2_test, pm[test_idx],
                                y_val[test_idx])
        _, _, p_13_v = _pnl(0.02, (0.06, 0.08), b_13_test, pm[test_idx],
                                  y_val[test_idx])
        delta = p_13_v - p_d2_v
        fold_results.append({"fold": fi + 1,
                                 "auc_d2": auc_d2, "auc_d13": auc_13,
                                 "pnl_d2": p_d2_v, "pnl_d13": p_13_v,
                                 "delta": delta,
                                 "alpha_d13": a_13, "gamma_d13": g_13})
        print(f"  {fi+1:>4d}  {len(test_idx):>6d}  "
              f"{auc_d2:>6.4f}  {auc_13:>7.4f}   "
              f"{p_d2_v:>+8.3f}  {p_13_v:>+9.3f}  {delta:>+7.3f}",
              file=sys.stderr)

    # ---- Stacked across all folds ----
    print(f"\n=== STACKED TEST SET (n={n_val}) ===", file=sys.stderr)
    auc_st_d2 = roc_auc_score(y_val, stacked_b_d2)
    auc_st_13 = roc_auc_score(y_val, stacked_b_d13)
    ll_st_d2 = log_loss(y_val, np.clip(stacked_b_d2, EPS, 1 - EPS))
    ll_st_13 = log_loss(y_val, np.clip(stacked_b_d13, EPS, 1 - EPS))
    print(f"  AUC blend:    D2 {auc_st_d2:.4f}  D13 {auc_st_13:.4f}  "
          f"Δ {auc_st_13 - auc_st_d2:+.4f}", file=sys.stderr)
    print(f"  log-loss:     D2 {ll_st_d2:.4f}  D13 {ll_st_13:.4f}  "
          f"Δ {ll_st_13 - ll_st_d2:+.4f}", file=sys.stderr)

    # PnL sweep on stacked
    print(f"\n  PnL/$ sweep on stacked OOS predictions:", file=sys.stderr)
    for thr in [0.02, 0.04, 0.06, 0.10, 0.15]:
        n_d2, _, p_d2_v = _pnl(thr, (0.06, 0.08), stacked_b_d2, pm, y_val)
        n_13, _, p_13_v = _pnl(thr, (0.06, 0.08), stacked_b_d13, pm, y_val)
        print(f"    thr={thr:.2f}  D2 n={n_d2} PnL/$={p_d2_v:+.3f}  "
              f"D13 n={n_13} PnL/$={p_13_v:+.3f}  Δ={p_13_v-p_d2_v:+.3f}",
              file=sys.stderr)

    # Bootstrap CI on (D2 - D13) log-loss
    rng = np.random.default_rng(SEED)
    deltas = np.empty(2000)
    for i in range(2000):
        idx = rng.integers(0, n_val, n_val)
        deltas[i] = (log_loss(y_val[idx], stacked_b_d2[idx])
                       - log_loss(y_val[idx], stacked_b_d13[idx]))
    lo_ci, hi_ci = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    p_d13_better = float((deltas > 0).mean())
    print(f"\n  Bootstrap Δ-logloss (D2-D13, +ve = D13 better):",
          file=sys.stderr)
    print(f"    95% CI: [{lo_ci:+.5f}, {hi_ci:+.5f}]   "
          f"P(D13 < D2): {p_d13_better:.3f}", file=sys.stderr)

    # Per-fold win counts
    pnl_wins = sum(1 for r in fold_results if r["delta"] > 0)
    auc_wins = sum(1 for r in fold_results if r["auc_d13"] > r["auc_d2"])
    print(f"\n  Fold wins vs D2:  PnL/$ {pnl_wins}/{N_FOLDS}  "
          f"AUC {auc_wins}/{N_FOLDS}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
