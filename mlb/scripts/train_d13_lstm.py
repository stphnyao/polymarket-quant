#!/usr/bin/env python3
"""D13: LSTM on team-form sequences.

For each game we predict, build two sequences:
  - home team's last L=20 games (chronologically before this game)
  - away team's last L=20 games
Each game in the sequence is a (rs, ra, run_diff, won, days_rest,
opp_kf_strength) tuple.

Architecture:
  home_seq → LSTM_home → encode (32-dim)
  away_seq → LSTM_away → encode (32-dim)
  concat   → MLP → sigmoid → P(home wins)

Both LSTMs share weights (a "team encoder"). Inference handles teams
with < L prior games via zero-padding.

Output:
    data/historical/predictions_d13.parquet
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
SEQ_LEN = 20
SEQ_FEATS = 6


def _build_team_sequences(g: pd.DataFrame) -> dict:
    """Return {(team_id, gamePk): (seq_array_shape=(SEQ_LEN, SEQ_FEATS), n_prior)}
    Sequences are chronologically PRIOR to the gamePk. Zero-padded at start
    if < SEQ_LEN prior games."""
    g = g.sort_values(["team_id", "game_date", "gamePk"]).reset_index(drop=True)
    g["won"] = (g["rs"] > g["ra"]).astype(int)
    g["run_diff"] = g["rs"] - g["ra"]
    # Per-team rolling history
    seq_dict = {}
    for tid, sub in g.groupby("team_id"):
        sub = sub.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
        feats = sub[["rs", "ra", "run_diff", "won", "rest_days",
                       "opp_quality"]].fillna(0).values.astype(np.float32)
        for i, gpk in enumerate(sub["gamePk"].values):
            if i == 0:
                seq = np.zeros((SEQ_LEN, SEQ_FEATS), dtype=np.float32)
                n_prior = 0
            else:
                lo = max(0, i - SEQ_LEN)
                hist = feats[lo:i]
                if len(hist) < SEQ_LEN:
                    pad = np.zeros((SEQ_LEN - len(hist), SEQ_FEATS),
                                       dtype=np.float32)
                    seq = np.concatenate([pad, hist], axis=0)
                else:
                    seq = hist
                n_prior = min(i, SEQ_LEN)
            seq_dict[(int(tid), int(gpk))] = (seq, n_prior)
    return seq_dict


class TeamFormLSTM(nn.Module):
    """Despite the name, uses GRU instead of LSTM. PyTorch CPU LSTM hit a
    SIGFPE on this VPS; GRU avoids the issue with similar expressiveness."""
    def __init__(self, n_feats: int = SEQ_FEATS, hidden: int = 32,
                  mlp_hidden: int = 32):
        super().__init__()
        self.rnn = nn.GRU(n_feats, hidden, batch_first=True, num_layers=1)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(mlp_hidden, 1),
        )
    def forward(self, home_seq, away_seq):
        _, h_h = self.rnn(home_seq)
        _, h_a = self.rnn(away_seq)
        h = torch.cat([h_h[-1], h_a[-1]], dim=-1)
        return self.head(h).squeeze(-1)


def main() -> int:
    torch.manual_seed(SEED); np.random.seed(SEED)
    print(f"[D13 LSTM] device={DEVICE}", file=sys.stderr)

    # Load HOME perspective only (need to map home_team → seq + away_team → seq)
    g_all = pd.read_parquet(DATA / "features.parquet",
                                columns=["gamePk", "team_id", "opp_id",
                                         "season", "is_home", "rs", "ra",
                                         "game_date", "rest_days",
                                         "prev_pythag_winpct",
                                         "opp_prev_pythag_winpct",
                                         "rolling_rs", "rolling_ra"])
    # kf_strength_team is added by add_kf_features; not in raw features.parquet
    # Use opp_prev_pythag_winpct as the "opp_quality" feature instead.
    g_all["opp_quality"] = g_all["opp_prev_pythag_winpct"].fillna(0.5)
    g_all["game_date"] = pd.to_datetime(g_all["game_date"])
    # All rows for sequence-building (we want EACH team's home + away games)
    print(f"  building team sequences across {len(g_all):,} rows ...",
          file=sys.stderr)
    t0 = time.time()
    seq_dict = _build_team_sequences(g_all)
    print(f"  built {len(seq_dict):,} (team, game) sequences in "
          f"{time.time()-t0:.1f}s", file=sys.stderr)

    # Filter to home perspective for predictions
    home = g_all[g_all["is_home"] == 1].copy()
    home["y"] = (home["rs"] > home["ra"]).astype(int)
    # Need pm_p — pull from benter
    g_pm = ev._prep_dataframe()
    home = home.merge(g_pm[["gamePk", "pm_p"]],
                          on="gamePk", how="left")
    home = home.dropna(subset=["rolling_rs", "rolling_ra"]).copy()
    home = home.sort_values(["game_date", "gamePk"]).reset_index(drop=True)

    train_seasons = list(range(2019, 2025))
    train = home[home["season"].isin(train_seasons)].dropna(
        subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
    val = home[home["pm_p"].notna()].copy()
    print(f"  train n={len(train)}  val n={len(val)}", file=sys.stderr)

    # Build sequence inputs
    def make_sequences(df):
        h_seqs = []; a_seqs = []; ys = []; gpks = []
        for r in df.itertuples(index=False):
            gpk = int(r.gamePk)
            h_tid = int(r.team_id)
            a_tid = int(r.opp_id)
            h_pair = seq_dict.get((h_tid, gpk))
            a_pair = seq_dict.get((a_tid, gpk))
            if h_pair is None or a_pair is None:
                continue
            h_seqs.append(h_pair[0])
            a_seqs.append(a_pair[0])
            ys.append(int(r.y))
            gpks.append(gpk)
        return (np.stack(h_seqs), np.stack(a_seqs),
                np.array(ys), np.array(gpks))

    print("  preparing tensors ...", file=sys.stderr)
    h_tr, a_tr, y_tr, gpk_tr = make_sequences(train)
    h_v, a_v, y_v_arr, gpk_v = make_sequences(val)
    print(f"  train tensors: home seq {h_tr.shape}, away seq {a_tr.shape}",
          file=sys.stderr)
    print(f"  val tensors:   home seq {h_v.shape},  away seq {a_v.shape}",
          file=sys.stderr)

    # Standardize per-feature using train stats
    mean = h_tr.reshape(-1, SEQ_FEATS).mean(axis=0)
    std = h_tr.reshape(-1, SEQ_FEATS).std(axis=0) + EPS
    h_tr = (h_tr - mean) / std
    a_tr = (a_tr - mean) / std
    h_v = (h_v - mean) / std
    a_v = (a_v - mean) / std

    Xh_tr = torch.tensor(h_tr, dtype=torch.float32, device=DEVICE)
    Xa_tr = torch.tensor(a_tr, dtype=torch.float32, device=DEVICE)
    yT_tr = torch.tensor(y_tr, dtype=torch.float32, device=DEVICE)
    Xh_v = torch.tensor(h_v, dtype=torch.float32, device=DEVICE)
    Xa_v = torch.tensor(a_v, dtype=torch.float32, device=DEVICE)

    # 10% ES split
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(y_tr))
    n_es = len(y_tr) // 10
    es_idx = perm[:n_es]; tr_idx = perm[n_es:]

    model = TeamFormLSTM().to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    bce = nn.BCEWithLogitsLoss()
    print(f"  model params: {sum(p.numel() for p in model.parameters())}",
          file=sys.stderr)

    best_es_loss = float("inf"); best_state = None
    patience = 10; bad = 0
    batch_size = 256
    n_batches = (len(tr_idx) + batch_size - 1) // batch_size
    t0 = time.time()
    for epoch in range(80):
        model.train()
        permb = rng.permutation(len(tr_idx))
        for bi in range(n_batches):
            ix = tr_idx[permb[bi*batch_size:(bi+1)*batch_size]]
            ix_t = torch.tensor(ix, device=DEVICE)
            logits = model(Xh_tr[ix_t], Xa_tr[ix_t])
            loss = bce(logits, yT_tr[ix_t])
            opt.zero_grad(); loss.backward(); opt.step()
        # ES
        model.eval()
        with torch.no_grad():
            es_ix = torch.tensor(es_idx, device=DEVICE)
            es_logits = model(Xh_tr[es_ix], Xa_tr[es_ix])
            es_loss = bce(es_logits, yT_tr[es_ix]).item()
        if es_loss < best_es_loss - 1e-4:
            best_es_loss = es_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
        if (epoch+1) % 5 == 0:
            print(f"    epoch {epoch+1}  ES loss = {es_loss:.4f}",
                  file=sys.stderr)
    model.load_state_dict(best_state)
    print(f"  trained in {time.time()-t0:.1f}s ({epoch+1} epochs)",
          file=sys.stderr)

    # Predict on val
    model.eval()
    with torch.no_grad():
        logits_v = model(Xh_v, Xa_v)
        p_raw = torch.sigmoid(logits_v).cpu().numpy()

    # Get matching val rows + pm. Dedup gamePks first (some games may
    # appear twice in home; we want one row per gamePk for eval).
    val_unique = val.drop_duplicates(subset=["gamePk"])
    val_for_eval = val_unique.set_index("gamePk").loc[gpk_v].reset_index()
    pm = val_for_eval["pm_p"].clip(EPS, 1 - EPS).values
    y_val_aligned = val_for_eval["y"].values

    iso = IsotonicRegression(out_of_bounds="clip").fit(p_raw, y_val_aligned)
    p_iso = np.clip(iso.predict(p_raw), 1 - CAP, CAP)
    a, gm, a_lo, a_hi = ev.fit_alpha_gamma(p_iso, pm, y_val_aligned, n_bootstrap=200)
    p_blend = expit(a * logit(np.clip(p_iso, EPS, 1 - EPS))
                       + gm * logit(pm))

    print(f"\n=== D13 LSTM on val (n={len(y_val_aligned)}) ===")
    print(f"  α = {a:+.3f}  γ = {gm:+.3f}  CI [{a_lo:+.3f}, {a_hi:+.3f}]")
    print(f"  AUC raw    = {roc_auc_score(y_val_aligned, p_raw):.4f}")
    print(f"  AUC iso    = {roc_auc_score(y_val_aligned, p_iso):.4f}")
    print(f"  AUC blend  = {roc_auc_score(y_val_aligned, p_blend):.4f}")
    print(f"  logloss blend = {log_loss(y_val_aligned, p_blend):.4f}")
    print(f"  market logloss = {log_loss(y_val_aligned, pm):.4f}")

    # Save predictions
    out = val_for_eval[["gamePk", "game_date", "season", "y", "pm_p"]].copy()
    out["p_d13_raw"] = p_raw
    out["p_d13_iso"] = p_iso
    out["p_d13_blend"] = p_blend
    out_path = DATA / "predictions_d13.parquet"
    out.to_parquet(out_path, index=False)
    print(f"wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
