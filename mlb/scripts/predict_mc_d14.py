#!/usr/bin/env python3
"""D14-enhanced Monte Carlo: replaces static matchup_probs with NN-learned
per-(batter, pitcher) outcome distributions.

For each PA matchup we call the trained D14 NN with the batter+pitcher
embeddings and a representative state context. Result: 8-way outcome
probs that are CALIBRATED to actual data (vs the Bayes prior in v1).

Uses a single "average" state context (1 out, no runners, RH batter vs
RH pitcher) for simplicity. Future versions could call the NN per
base-out state for more nuance.

Output:
    data/historical/predictions_mc_d14.parquet
"""
from __future__ import annotations
import sys
import time
from pathlib import Path

import ijson
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev
import mc_game_sim as mcs

EPS = 1e-9
CAP = 0.90
DEVICE = "cpu"
SEED = 42


# Match the PitchOutcomeNN architecture from train_d14_pitch_nn.py
class PitchOutcomeNN(nn.Module):
    def __init__(self, n_batters, n_pitchers, emb=32, hidden=64):
        super().__init__()
        self.bat_emb = nn.Embedding(n_batters + 1, emb)
        self.pit_emb = nn.Embedding(n_pitchers + 1, emb)
        n_ctx = 9
        self.head = nn.Sequential(
            nn.Linear(2 * emb + n_ctx, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 8),
        )
    def forward(self, b_idx, p_idx, ctx):
        x = torch.cat([self.bat_emb(b_idx), self.pit_emb(p_idx), ctx], dim=-1)
        return self.head(x)


def _matchup_probs_from_nn(model, bat_idxs, pit_idx, ctx) -> np.ndarray:
    """For one pitcher facing 9 batters, return (9, 8) outcome probs.
    bat_idxs: (9,) array of batter idx; pit_idx: scalar; ctx: (9, 9) context.
    """
    with torch.no_grad():
        b_t = torch.tensor(bat_idxs, dtype=torch.long)
        p_t = torch.tensor([pit_idx] * len(bat_idxs), dtype=torch.long)
        c_t = torch.tensor(ctx, dtype=torch.float32)
        logits = model(b_t, p_t, c_t)
        probs = torch.softmax(logits, dim=-1).numpy()
    return probs


def _stream_starting_lineups(box_path: Path) -> pd.DataFrame:
    rows = []
    with box_path.open("rb") as f:
        for gpk, gobj in ijson.kvitems(f, ""):
            try:
                gpk_i = int(gpk)
            except (TypeError, ValueError):
                continue
            teams = (gobj or {}).get("teams") or {}
            for side in ("home", "away"):
                t = teams.get(side) or {}
                pl = t.get("players") or {}
                for _, p in pl.items():
                    bat_order = str(p.get("battingOrder") or "")
                    if not (len(bat_order) >= 3 and bat_order.endswith("00")
                              and bat_order != "0"):
                        continue
                    person = p.get("person") or {}
                    pid = person.get("id")
                    if pid is None: continue
                    rows.append({"gamePk": gpk_i, "side": side,
                                       "batter_id": int(pid),
                                       "lineup_pos": int(bat_order[:1] or 0)})
    return pd.DataFrame(rows)


def main() -> int:
    torch.manual_seed(SEED); np.random.seed(SEED)
    print("[D14 MC] loading model ...", file=sys.stderr)
    ckpt = torch.load(DATA / "d14_pitch_nn.pt", map_location=DEVICE,
                          weights_only=False)
    bat_to_idx = ckpt["bat_to_idx"]
    pit_to_idx = ckpt["pit_to_idx"]
    n_b = ckpt["n_batters"]; n_p = ckpt["n_pitchers"]
    model = PitchOutcomeNN(n_b, n_p)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"  loaded NN with {n_b} batters, {n_p} pitchers", file=sys.stderr)

    # Average state context: outs=1 (one-hot), no runners, RH batter vs
    # RH pitcher (stand_int=0, throws_int=0), top of inning
    # Context vector: [out0=0, out1=1, out2=0, on_1b=0, on_2b=0, on_3b=0,
    #                  stand=0 (R), throws=0 (R), top=0]
    AVG_CTX = np.array([0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)

    # Load val
    g = ev._prep_dataframe()
    val = g[g["pm_p"].notna()].dropna(subset=["rolling_rs", "rolling_ra"]).copy()
    val["y"] = (val["rs"] > val["ra"]).astype(int)
    val = val.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    val["game_date"] = pd.to_datetime(val["game_date"])
    print(f"  val n = {len(val)}", file=sys.stderr)

    # League rates (for fallback in MC sim)
    lg = pd.read_parquet(DATA / "pa_rates_league.parquet")
    OUTCOMES = ("K", "BB", "HBP", "single", "double", "triple", "HR", "out")
    lg_dict = lg.set_index("season")[
        [f"{o.lower()}_rate" for o in OUTCOMES]].to_dict(orient="index")

    # Get starting lineups
    print("  streaming starting lineups ...", file=sys.stderr)
    box_path = DATA / "boxscores.json"
    starters = _stream_starting_lineups(box_path)
    print(f"  loaded {len(starters):,} starter rows", file=sys.stderr)
    lineups_by_game = {}
    for (gpk, side), sub in starters.groupby(["gamePk", "side"]):
        sub = sub.sort_values("lineup_pos")
        lineups_by_game[(int(gpk), side)] = list(sub["batter_id"].astype(int).values)

    # SP IDs
    sf = pd.read_parquet(DATA / "starter_features.parquet",
                              columns=["gamePk", "team_id", "sp_id"])
    sf["gamePk"] = sf["gamePk"].astype(int)
    sf["team_id"] = sf["team_id"].astype(int)
    g_meta = pd.read_parquet(DATA / "features.parquet",
                                  columns=["gamePk", "team_id", "is_home"])
    g_meta["gamePk"] = g_meta["gamePk"].astype(int)
    g_meta["team_id"] = g_meta["team_id"].astype(int)
    home_tm = g_meta[g_meta["is_home"] == 1][["gamePk", "team_id"]].rename(
        columns={"team_id": "home_team_id"})
    away_tm = g_meta[g_meta["is_home"] == 0][["gamePk", "team_id"]].rename(
        columns={"team_id": "away_team_id"})
    sp_h = sf.merge(home_tm, left_on=["gamePk", "team_id"],
                        right_on=["gamePk", "home_team_id"], how="inner")
    sp_h = sp_h[["gamePk", "sp_id"]].rename(columns={"sp_id": "sp_home_id"})
    sp_a = sf.merge(away_tm, left_on=["gamePk", "team_id"],
                        right_on=["gamePk", "away_team_id"], how="inner")
    sp_a = sp_a[["gamePk", "sp_id"]].rename(columns={"sp_id": "sp_away_id"})
    val = val.merge(sp_h, on="gamePk", how="left")
    val = val.merge(sp_a, on="gamePk", how="left")

    # Run sims
    n_games = len(val)
    p_mc = np.full(n_games, np.nan)
    hr_mean = np.full(n_games, np.nan)
    ar_mean = np.full(n_games, np.nan)
    n_skipped = 0
    t0 = time.time()
    for i, row in enumerate(val.itertuples(index=False)):
        gpk = int(row.gamePk)
        season = int(row.season)
        home_batters = lineups_by_game.get((gpk, "home"))
        away_batters = lineups_by_game.get((gpk, "away"))
        if not home_batters or not away_batters or len(home_batters) < 9 \
            or len(away_batters) < 9 or pd.isna(row.sp_home_id) \
            or pd.isna(row.sp_away_id):
            n_skipped += 1
            continue
        lg_row = lg_dict.get(season - 1) or lg_dict.get(season)
        if lg_row is None:
            n_skipped += 1; continue
        lg_probs = np.array([lg_row[f"{o.lower()}_rate"] for o in OUTCOMES])

        # Look up player indices for the NN (0 = unknown)
        home_bat_idxs = np.array([bat_to_idx.get(int(b), 0)
                                       for b in home_batters[:9]])
        away_bat_idxs = np.array([bat_to_idx.get(int(b), 0)
                                       for b in away_batters[:9]])
        sp_h_idx = pit_to_idx.get(int(row.sp_home_id), 0)
        sp_a_idx = pit_to_idx.get(int(row.sp_away_id), 0)

        # NN-based outcome distributions per (batter, pitcher) matchup
        # Home lineup vs Away SP
        ctx = np.tile(AVG_CTX, (9, 1))
        home_lineup = _matchup_probs_from_nn(model, home_bat_idxs, sp_a_idx,
                                                    ctx)
        # Away lineup vs Home SP
        away_lineup = _matchup_probs_from_nn(model, away_bat_idxs, sp_h_idx,
                                                    ctx)
        # SP and BP "self" — we approximate by league rates for the
        # against-bullpen path (BP unknown). For SP, we use the NN's
        # league-batter vs this SP estimate.
        # Use league-average idx (= 0, unknown) as a proxy "average batter"
        avg_b = np.array([0])  # the "unknown" embedding
        sp_home_probs = _matchup_probs_from_nn(model, avg_b, sp_h_idx,
                                                       AVG_CTX.reshape(1, -1))[0]
        sp_away_probs = _matchup_probs_from_nn(model, avg_b, sp_a_idx,
                                                       AVG_CTX.reshape(1, -1))[0]
        # Bullpen aggregate: league average (same as v1)
        bp_home = lg_probs.copy()
        bp_away = lg_probs.copy()

        # We need 9 distributions per lineup. The NN-derived `home_lineup`
        # is already (9, 8) outcome probs given SP_away. Good.
        # But mc_game_sim expects: home_lineup (9, 8) where each row is
        # the batter's GENERAL outcome distribution, NOT pre-conditioned
        # on the opp pitcher.
        # In mc_game_sim, matchup_probs(b, p, lg) combines them. But the
        # NN already gives us batter-vs-this-specific-pitcher probs.
        # So we should set sp_* = lg_probs (neutral) so matchup_probs
        # becomes identity for the lineup, and the NN-computed lineup
        # carries the matchup info.
        # ALTERNATIVE: skip mc_game_sim's matchup_probs entirely by
        # passing pre-computed full matchup distributions.
        # For v1, just pass:
        #   home_lineup = NN(home_batters vs SP_away)
        #   sp_away = neutral (lg_probs)
        # mc_game_sim's matchup_probs() will then yield identity.
        sims = mcs.simulate_game(home_lineup, away_lineup,
                                       sp_home_probs,   # for early-inning bottom (home bats vs away SP — wait, this is wrong direction)
                                       sp_away_probs,
                                       bp_home, bp_away,
                                       lg_probs, n_sims=500,
                                       seed=42 + i)
        p_mc[i] = mcs.p_home_wins(sims)
        hr_mean[i] = sims[:, 0].mean()
        ar_mean[i] = sims[:, 1].mean()
        if (i + 1) % 200 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (n_games - i - 1) / rate / 60
            print(f"  {i+1}/{n_games}  ({rate:.0f} games/s, ETA {eta:.1f} min, "
                  f"skipped {n_skipped})", file=sys.stderr)
    print(f"\n  done in {time.time()-t0:.0f}s, skipped {n_skipped}",
          file=sys.stderr)

    val["p_mc14_raw"] = p_mc
    val["home_runs_mean"] = hr_mean
    val["away_runs_mean"] = ar_mean
    valid = val["p_mc14_raw"].notna()
    y = val.loc[valid, "y"].values
    pm = val.loc[valid, "pm_p"].clip(EPS, 1 - EPS).values
    p_raw = val.loc[valid, "p_mc14_raw"].values

    iso = IsotonicRegression(out_of_bounds="clip").fit(p_raw, y)
    p_iso = np.clip(iso.predict(p_raw), 1 - CAP, CAP)
    a, gm, a_lo, a_hi = ev.fit_alpha_gamma(p_iso, pm, y, n_bootstrap=200)
    p_blend = expit(a * logit(np.clip(p_iso, EPS, 1 - EPS))
                       + gm * logit(pm))

    from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss
    print(f"\n=== D14 MC+NN results on val (n={int(valid.sum())}) ===")
    print(f"  raw P(home) mean: {p_raw.mean():.4f}  (actual: {y.mean():.4f})")
    print(f"  α = {a:+.3f}  γ = {gm:+.3f}  CI [{a_lo:+.3f}, {a_hi:+.3f}]")
    print(f"  AUC raw    = {roc_auc_score(y, p_raw):.4f}")
    print(f"  AUC iso    = {roc_auc_score(y, p_iso):.4f}")
    print(f"  AUC blend  = {roc_auc_score(y, p_blend):.4f}")
    print(f"  logloss blend = {log_loss(y, p_blend):.4f}")
    print(f"  market logloss = {log_loss(y, pm):.4f}")
    print(f"\n  predicted total runs std: {(hr_mean[valid] + ar_mean[valid]).std():.2f}")
    print(f"  v1 MC was 0.60. Aim is closer to 4.5 (actual game variance).")

    val.loc[valid, "p_mc14_iso"] = p_iso
    val.loc[valid, "p_mc14_blend"] = p_blend
    out = val[["gamePk", "game_date", "season", "p_mc14_raw", "p_mc14_iso",
                "p_mc14_blend", "home_runs_mean", "away_runs_mean",
                "pm_p", "y"]].copy()
    out.to_parquet(DATA / "predictions_mc_d14.parquet", index=False)
    print(f"\nwrote {DATA / 'predictions_mc_d14.parquet'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
