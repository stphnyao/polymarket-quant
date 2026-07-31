#!/usr/bin/env python3
"""D14: Pitch-outcome NN with batter + pitcher embeddings.

Trains a neural net that learns P(PA outcome | batter, pitcher, base_out_state)
from real Statcast PAs. Replaces the static matchup_probs in the MC sim
with this learned matchup model.

Architecture:
  batter_id   → Embedding(64)
  pitcher_id  → Embedding(64)
  state context (outs, on1b, on2b, on3b, batter_hand, pitcher_hand,
                  inning_topbot)   → concat
  → MLP → softmax over 8 outcomes

Training data: ALL PAs in 2019-2024 (~1.2M PAs).
Holdout: 2025-2026 PAs for sanity-check log-loss.

Output:
    data/historical/d14_pitch_nn.pt
    data/historical/d14_player_id_to_idx.json
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
PBP_DIR = DATA / "statcast_pbp"

EPS = 1e-9
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUTCOMES = ("K", "BB", "HBP", "single", "double", "triple", "HR", "out")
N_OUTCOMES = len(OUTCOMES)
EVENT_MAP = {
    "strikeout": 0, "strikeout_double_play": 0,
    "walk": 1, "hit_by_pitch": 2,
    "single": 3, "double": 4, "triple": 5, "home_run": 6,
    "field_out": 7, "force_out": 7,
    "grounded_into_double_play": 7, "double_play": 7,
    "fielders_choice": 7, "fielders_choice_out": 7,
    "sac_fly": 7, "sac_bunt": 7, "sac_fly_double_play": 7,
    "field_error": 3, "catcher_interf": 1,
}


def _load_pa_data(years: list[int]) -> pd.DataFrame:
    paths = []
    for y in years:
        paths.extend(sorted(PBP_DIR.glob(f"pbp_{y}_*.parquet")))
    cols = ["batter", "pitcher", "game_year", "events", "outs_when_up",
            "on_1b", "on_2b", "on_3b", "stand", "p_throws", "inning_topbot"]
    dfs = []
    for p in paths:
        try:
            dfs.append(pd.read_parquet(p, columns=cols))
        except Exception:
            pass
    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True)
    df = df[df["events"].notna()].copy()
    df["outcome"] = df["events"].map(EVENT_MAP)
    df = df[df["outcome"].notna()].copy()
    df["on_1b"] = df["on_1b"].notna().astype(int)
    df["on_2b"] = df["on_2b"].notna().astype(int)
    df["on_3b"] = df["on_3b"].notna().astype(int)
    df["stand_int"] = (df["stand"] == "L").astype(int)
    df["throws_int"] = (df["p_throws"] == "L").astype(int)
    df["top_int"] = (df["inning_topbot"] == "Top").astype(int)
    df["outs"] = df["outs_when_up"].fillna(0).astype(int).clip(0, 2)
    return df


class PitchOutcomeNN(nn.Module):
    def __init__(self, n_batters, n_pitchers, emb=32, hidden=64):
        super().__init__()
        self.bat_emb = nn.Embedding(n_batters + 1, emb)
        self.pit_emb = nn.Embedding(n_pitchers + 1, emb)
        # Context features: outs (3), on_1b/2b/3b (3), stand (1), throws (1), top (1) = 9 dims
        n_ctx = 9
        self.head = nn.Sequential(
            nn.Linear(2 * emb + n_ctx, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, N_OUTCOMES),
        )
    def forward(self, b_idx, p_idx, ctx):
        be = self.bat_emb(b_idx)
        pe = self.pit_emb(p_idx)
        x = torch.cat([be, pe, ctx], dim=-1)
        return self.head(x)


def main() -> int:
    torch.manual_seed(SEED); np.random.seed(SEED)
    print(f"[D14 pitch NN] device={DEVICE}", file=sys.stderr)

    print("loading PAs 2019-2024 (train) ...", file=sys.stderr)
    train_df = _load_pa_data([2019, 2020, 2021, 2022, 2023, 2024])
    print(f"  train PAs: {len(train_df):,}", file=sys.stderr)
    print("loading PAs 2025-2026 (val) ...", file=sys.stderr)
    val_df = _load_pa_data([2025, 2026])
    print(f"  val PAs: {len(val_df):,}", file=sys.stderr)

    # Build batter + pitcher id → index mapping (from TRAIN only, then add
    # val-only ids as "unknown")
    all_batters = sorted(set(train_df["batter"].unique())
                              | set(val_df["batter"].unique()))
    all_pitchers = sorted(set(train_df["pitcher"].unique())
                                | set(val_df["pitcher"].unique()))
    bat_to_idx = {int(b): i + 1 for i, b in enumerate(all_batters)}  # 0 = unknown
    pit_to_idx = {int(p): i + 1 for i, p in enumerate(all_pitchers)}
    print(f"  {len(bat_to_idx)} unique batters, {len(pit_to_idx)} unique pitchers",
          file=sys.stderr)

    def encode(df):
        b_idx = df["batter"].astype(int).map(bat_to_idx).fillna(0).astype(int).values
        p_idx = df["pitcher"].astype(int).map(pit_to_idx).fillna(0).astype(int).values
        ctx = np.column_stack([
            (df["outs"] == 0).astype(int),
            (df["outs"] == 1).astype(int),
            (df["outs"] == 2).astype(int),
            df["on_1b"].values, df["on_2b"].values, df["on_3b"].values,
            df["stand_int"].values, df["throws_int"].values, df["top_int"].values,
        ]).astype(np.float32)
        y = df["outcome"].values.astype(np.int64)
        return b_idx, p_idx, ctx, y

    b_tr, p_tr, c_tr, y_tr = encode(train_df)
    b_v, p_v, c_v, y_v = encode(val_df)

    # Tensors
    Btr = torch.tensor(b_tr, dtype=torch.long, device=DEVICE)
    Ptr = torch.tensor(p_tr, dtype=torch.long, device=DEVICE)
    Ctr = torch.tensor(c_tr, dtype=torch.float32, device=DEVICE)
    Ytr = torch.tensor(y_tr, dtype=torch.long, device=DEVICE)
    Bv = torch.tensor(b_v, dtype=torch.long, device=DEVICE)
    Pv = torch.tensor(p_v, dtype=torch.long, device=DEVICE)
    Cv = torch.tensor(c_v, dtype=torch.float32, device=DEVICE)
    Yv = torch.tensor(y_v, dtype=torch.long, device=DEVICE)

    # 10% ES split from train
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(y_tr))
    n_es = len(y_tr) // 20
    es_idx = torch.tensor(perm[:n_es], dtype=torch.long, device=DEVICE)
    tr_idx_np = perm[n_es:]

    model = PitchOutcomeNN(len(bat_to_idx), len(pit_to_idx)).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-5)
    ce = nn.CrossEntropyLoss()
    print(f"  model params: {sum(p.numel() for p in model.parameters()):,}",
          file=sys.stderr)

    best_es_loss = float("inf"); best_state = None
    patience = 4; bad = 0
    batch_size = 4096
    n_batches = (len(tr_idx_np) + batch_size - 1) // batch_size
    t0 = time.time()
    for epoch in range(15):
        model.train()
        rng_b = np.random.default_rng(SEED + epoch)
        permb = rng_b.permutation(len(tr_idx_np))
        for bi in range(n_batches):
            ix_np = tr_idx_np[permb[bi*batch_size:(bi+1)*batch_size]]
            ix = torch.tensor(ix_np, dtype=torch.long, device=DEVICE)
            logits = model(Btr[ix], Ptr[ix], Ctr[ix])
            loss = ce(logits, Ytr[ix])
            opt.zero_grad(); loss.backward(); opt.step()
        # ES
        model.eval()
        with torch.no_grad():
            es_logits = model(Btr[es_idx], Ptr[es_idx], Ctr[es_idx])
            es_loss = ce(es_logits, Ytr[es_idx]).item()
        print(f"    epoch {epoch+1}  ES loss = {es_loss:.4f}  "
              f"({time.time()-t0:.0f}s elapsed)", file=sys.stderr)
        if es_loss < best_es_loss - 1e-4:
            best_es_loss = es_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(best_state)
    print(f"  trained in {time.time()-t0:.1f}s ({epoch+1} epochs)",
          file=sys.stderr)

    # Val log-loss (compared to constant league rates baseline)
    model.eval()
    with torch.no_grad():
        # Predict in batches to avoid OOM
        all_probs = []
        bs = 16384
        for i in range(0, len(Bv), bs):
            logits = model(Bv[i:i+bs], Pv[i:i+bs], Cv[i:i+bs])
            probs = torch.softmax(logits, dim=-1)
            all_probs.append(probs.cpu().numpy())
        val_probs = np.vstack(all_probs)
    val_ll = log_loss(y_v, val_probs, labels=list(range(N_OUTCOMES)))
    # Baseline: constant league rates
    league_rates = np.array([y_tr.tolist().count(i) for i in range(N_OUTCOMES)],
                                dtype=float)
    league_rates /= league_rates.sum()
    baseline_probs = np.tile(league_rates, (len(y_v), 1))
    baseline_ll = log_loss(y_v, baseline_probs, labels=list(range(N_OUTCOMES)))
    print(f"\n  val log-loss (per-PA, 8-way):")
    print(f"    NN model: {val_ll:.4f}")
    print(f"    constant league baseline: {baseline_ll:.4f}")
    print(f"    Δ = {val_ll - baseline_ll:+.4f}  "
          f"(negative = model better)", file=sys.stderr)

    # Save model + mapping
    torch.save({
        "state_dict": best_state,
        "bat_to_idx": bat_to_idx,
        "pit_to_idx": pit_to_idx,
        "n_batters": len(bat_to_idx),
        "n_pitchers": len(pit_to_idx),
    }, DATA / "d14_pitch_nn.pt")
    print(f"\nwrote {DATA / 'd14_pitch_nn.pt'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
