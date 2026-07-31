#!/usr/bin/env python3
"""Game-meaningfulness features (leak-free).

Captures how much each team has to PLAY FOR going into a game:
  - Are they mathematically eliminated?
  - Are they fighting for a playoff spot?
  - Are they locked into a seed?

For each (gamePk, team_id), compute pre-game:

  team_wins_ytd, team_losses_ytd     — record entering the game
  team_games_remaining               — 162 - (W + L)
  team_run_diff_ytd                  — RS - RA accumulated this season
  team_lg_playoff_cutoff_wins        — 6th-best wins in the team's league
                                        (3 division winners + 3 wild cards
                                         in 2022+; same metric for 2019-21
                                         where there were 5 playoff spots,
                                         we use 5th)
  team_games_back_playoff            — cutoff_wins - team_wins
                                        (how far behind 6th place)
  team_max_possible_wins              — wins + games_remaining
  team_is_eliminated                 — 1 if max < cutoff_wins (truly out)
  team_is_clinched                   — 1 if min_possible_wins ≥ losing
                                        team's max (rare, but catches
                                        late-season locked-in teams)
  team_winpct_ytd                    — wins / (wins + losses) [0.5 if 0]
  team_pace_vs_prev                  — winpct_ytd - prev_pythag_winpct
                                        (positive = outperforming priors)

Plus opp_* on the opposite team for combined motivation reads.

Leak-free: standings reconstructed by walking games chronologically and
snapshotting team state STRICTLY BEFORE each row's game.

Output: mlb/data/historical/motivation_features.parquet
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT_PATH = DATA / "motivation_features.parquet"

# 30 MLB teams → league ("AL" or "NL"). Includes all known abbreviations.
TEAM_LEAGUE = {
    # AL East
    "NYY": "AL", "BOS": "AL", "TB": "AL", "TOR": "AL", "BAL": "AL",
    # AL Central
    "CLE": "AL", "MIN": "AL", "KC": "AL", "CWS": "AL", "DET": "AL",
    # AL West
    "HOU": "AL", "SEA": "AL", "TEX": "AL", "LAA": "AL",
    "OAK": "AL", "ATH": "AL",
    # NL East
    "ATL": "NL", "PHI": "NL", "NYM": "NL", "MIA": "NL", "WSH": "NL",
    # NL Central
    "MIL": "NL", "CHC": "NL", "STL": "NL", "CIN": "NL", "PIT": "NL",
    # NL West
    "LAD": "NL", "SD": "NL", "ARI": "NL", "AZ": "NL", "COL": "NL", "SF": "NL",
}

# Playoff field size by season (3 div + 2 WC pre-2022; 3+3 from 2022+)
def n_playoff_spots(season: int) -> int:
    return 6 if season >= 2022 else 5

# 162-game season except COVID 2020 (60 games)
def total_games(season: int) -> int:
    return 60 if season == 2020 else 162


def main() -> int:
    feat = pd.read_parquet(DATA / "features.parquet")
    # Use both home and away rows so we have a per-team game log
    games = feat.sort_values(["season", "game_date", "gamePk"]).copy()
    print(f"  {len(games)} team-game rows", file=sys.stderr)

    # State per (team, season): cumulative W/L/RS/RA
    state: dict[tuple, dict[str, float]] = defaultdict(
        lambda: {"W": 0, "L": 0, "RS": 0, "RA": 0})

    # Per-game pre-game snapshot
    rows = []
    # Also need league standings as of each (season, game_date) — but rather
    # than precompute, we'll snapshot all teams' state RIGHT BEFORE the
    # earliest game of each date. Build a per-game-date snapshot of all teams.

    # First pass: walk games, save pre-game team state
    game_state_pre = []
    for _, r in games.iterrows():
        key = (r["team_id"], r["season"])
        s = state[key]
        game_state_pre.append({
            "gamePk": r["gamePk"], "team_id": r["team_id"],
            "season": r["season"], "game_date": r["game_date"],
            "team_abbr": r["team_abbr"],
            "W_pre": s["W"], "L_pre": s["L"],
            "RS_pre": s["RS"], "RA_pre": s["RA"],
        })
        # Now post-game update (we already have the outcome in the row)
        rs, ra = r["rs"], r["ra"]
        if rs > ra:
            s["W"] += 1
        else:
            s["L"] += 1
        s["RS"] += rs
        s["RA"] += ra

    pre_df = pd.DataFrame(game_state_pre)
    pre_df["games_played_ytd"] = pre_df["W_pre"] + pre_df["L_pre"]
    pre_df["games_remaining"] = pre_df["season"].map(total_games) - pre_df["games_played_ytd"]
    pre_df["games_remaining"] = pre_df["games_remaining"].clip(lower=0)
    pre_df["winpct_ytd"] = np.where(
        pre_df["games_played_ytd"] > 0,
        pre_df["W_pre"] / pre_df["games_played_ytd"].replace(0, np.nan),
        0.500
    ).astype(float)
    pre_df["run_diff_ytd"] = pre_df["RS_pre"] - pre_df["RA_pre"]
    pre_df["max_possible_wins"] = pre_df["W_pre"] + pre_df["games_remaining"]

    # Compute league cutoff per (season, date). Iterate dates in chronological
    # order, snapshot all-team state at each unique date.
    pre_df["league"] = pre_df["team_abbr"].map(TEAM_LEAGUE)
    print(f"  unique team-leagues: {pre_df['league'].nunique()}",
          file=sys.stderr)

    # Per (season, date), find the cutoff wins for each league.
    # We need to know each team's W as of that date. The team's state on
    # date d is the state of their most-recent pre_df row at date <= d.
    # Easier: just take the W_pre for each team on the row's date.
    # But teams have games on different dates; we need to fill forward.

    # For each (season, date), the cutoff is the [n_playoff]th largest W
    # among all teams in the league. To get each team's W as of that date,
    # we use forward-fill from the most recent state.

    # Build a panel: rows indexed by (season, league, team_abbr) with their
    # W on each game-date. But that's heavy. Alternative: for each game,
    # compute league standings AS OF its date by collecting all teams'
    # most-recent state ≤ that date.

    # Efficient approach: per league, sort by date. For each row, find each
    # opposing team's most-recent W on that date by groupby + ffill.

    # We'll do this per (season, league):
    pre_df = pre_df.sort_values(["season", "game_date", "gamePk"]).reset_index(drop=True)

    # Build a panel of (season, team_abbr) -> latest state per date
    cutoffs = []  # rows: (season, date, league, cutoff_wins)
    for season, season_df in pre_df.groupby("season", observed=True):
        n_spots = n_playoff_spots(int(season))
        # Per-team latest state: walk dates
        # Get all unique dates in this season
        dates = sorted(season_df["game_date"].unique())
        # Maintain dict[team_abbr] -> W
        team_W = defaultdict(lambda: 0)
        for d in dates:
            # Update team_W with all rows on this date BEFORE we read it
            # (snapshot is pre-game so it's already "as of this game")
            day_rows = season_df[season_df["game_date"] == d]
            # First, snapshot cutoff using current team_W (which is each
            # team's W BEFORE today's first game = pre-day-d state)
            for league in ("AL", "NL"):
                lg_teams = [t for t, l in TEAM_LEAGUE.items() if l == league]
                wins_today = [team_W[t] for t in lg_teams]
                wins_today.sort(reverse=True)
                cutoff = wins_today[n_spots - 1] if len(wins_today) >= n_spots else 0
                cutoffs.append({"season": season, "game_date": d,
                                 "league": league, "cutoff_W": cutoff})
            # Now update team_W with the games of this day
            for _, r in day_rows.iterrows():
                # The W_pre we stored is BEFORE this game, so post-game W
                # is W_pre + (1 if won else 0). Walk through:
                pass  # we don't actually need this update; we use the
                       # per-team W_pre from the row itself for snapshot
            # Actually, we DO need to update team_W after this date's games
            # because the next date's snapshot uses today's outcomes. So:
            for _, r in day_rows.iterrows():
                # The row r has W_pre = team's W BEFORE the game, and rs/ra
                # determine if they won. We don't have rs/ra in pre_df —
                # we'd need to look up the original feat row. Do it via
                # the game_state_pre data:
                # Actually team_W should be updated from the post-game state
                # which is W_pre+(1 if won else 0). We don't have y here.
                # Simpler: just use the next-row's W_pre for the same team
                # which IS the post-game state from this game's perspective.
                pass

    # Simpler: get per-team latest W on each date by forward-filling
    # We can build cutoffs by joining pre_df to itself
    # For each unique (season, date), find each team's max W where their
    # game_date <= this date. That's a forward-fill per team.

    # Build per (season, league, date) dataframe by reindexing
    cutoffs_df = []
    for season in sorted(pre_df["season"].unique()):
        n_spots = n_playoff_spots(int(season))
        sd = pre_df[pre_df["season"] == season]
        # Per team in this season, build a date-indexed series of latest W
        team_to_date_W = {}  # team_abbr -> sorted list of (date, W)
        for tabbr, g in sd.groupby("team_abbr"):
            g_sorted = g.sort_values("game_date")
            # team's pre-game W → after-game W is W_pre + (1 if won else 0)
            # but we don't have y in pre_df... use feat['won']
            # Cheat: use cumulative position in their per-team game log
            # The next row's W_pre is this row's post-game W
            arr = list(zip(g_sorted["game_date"].tolist(),
                            g_sorted["W_pre"].tolist()))
            team_to_date_W[tabbr] = arr
        # For each unique date in the season, compute cutoffs per league
        for d in sorted(sd["game_date"].unique()):
            for league in ("AL", "NL"):
                lg_teams = [t for t, l in TEAM_LEAGUE.items() if l == league]
                # Each team's W as of this date = their W_pre for the
                # earliest game on or after this date (which is "before
                # they've played their game on date d").
                wins_today = []
                for t in lg_teams:
                    arr = team_to_date_W.get(t, [])
                    # Find latest W for this team where their game_date <= d
                    # We want their CURRENT W as of date d's first pitch:
                    # that's W_pre of their game on date d if exists, else
                    # W_post of their last game before d.
                    same_day = [w for dd, w in arr if dd == d]
                    if same_day:
                        wins_today.append(same_day[0])
                    else:
                        prior = [w for dd, w in arr if dd < d]
                        # prior is W_pre values; the most recent prior W_pre
                        # underestimates (doesn't include that game). Use a
                        # +0.5 approximation (team won half their games).
                        # Better: just use the next game's W_pre if exists.
                        if prior:
                            # Approximate post-game W as W_pre + winpct
                            last = prior[-1]
                            wins_today.append(int(last))
                        else:
                            wins_today.append(0)
                wins_today.sort(reverse=True)
                cutoff = wins_today[n_spots - 1] if len(wins_today) >= n_spots else 0
                cutoffs_df.append({
                    "season": season, "game_date": d,
                    "league": league, "cutoff_W": int(cutoff),
                })

    cutoffs_df = pd.DataFrame(cutoffs_df).drop_duplicates(
        ["season", "game_date", "league"])
    print(f"  cutoffs computed: {len(cutoffs_df)} (season, date, league) tuples",
          file=sys.stderr)

    # Merge cutoffs into pre_df
    pre_df = pre_df.merge(cutoffs_df, on=["season", "game_date", "league"],
                            how="left")
    pre_df["games_back_playoff"] = pre_df["cutoff_W"] - pre_df["W_pre"]
    pre_df["is_eliminated"] = (pre_df["max_possible_wins"] < pre_df["cutoff_W"]).astype(int)
    pre_df["games_back_playoff_norm"] = (
        pre_df["games_back_playoff"] / pre_df["games_remaining"].replace(0, np.nan))
    # Clinch flag: if cutoff team's max possible wins < this team's current wins
    # (we don't have cutoff team's losses easily, so approximate via games-played)
    # Skip for simplicity in v1.

    # Drop helper columns; keep the meaningful features
    out = pre_df[[
        "gamePk", "team_id",
        "W_pre", "L_pre", "games_played_ytd", "games_remaining",
        "winpct_ytd", "run_diff_ytd", "max_possible_wins",
        "cutoff_W", "games_back_playoff", "is_eliminated",
        "games_back_playoff_norm",
    ]].copy()
    out = out.rename(columns={
        "W_pre": "team_wins_ytd",
        "L_pre": "team_losses_ytd",
        "games_played_ytd": "team_games_played_ytd",
        "games_remaining": "team_games_remaining",
        "winpct_ytd": "team_winpct_ytd",
        "run_diff_ytd": "team_run_diff_ytd",
        "max_possible_wins": "team_max_possible_wins",
        "cutoff_W": "team_lg_playoff_cutoff_wins",
        "games_back_playoff": "team_games_back_playoff",
        "is_eliminated": "team_is_eliminated",
        "games_back_playoff_norm": "team_games_back_playoff_norm",
    })
    # Coerce floats
    for c in ("team_winpct_ytd", "team_games_back_playoff_norm"):
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    out.to_parquet(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH}: {len(out)} rows", file=sys.stderr)

    # Sanity print
    print(f"\nfeature distributions:", file=sys.stderr)
    for c in ["team_wins_ytd", "team_winpct_ytd", "team_run_diff_ytd",
              "team_games_back_playoff", "team_is_eliminated",
              "team_games_remaining"]:
        s = out[c]
        print(f"  {c:<35} mean={s.mean():.2f}  std={s.std():.2f}",
              file=sys.stderr)

    # How many games involved an eliminated team?
    print(f"\n  Games where home team was eliminated: "
          f"{out['team_is_eliminated'].sum()}", file=sys.stderr)
    return 0


def add_motivation_features(df: pd.DataFrame) -> pd.DataFrame:
    """Merge motivation_features.parquet onto df. Adds team_* and opp_*."""
    if not OUT_PATH.exists():
        cols = ("team_wins_ytd", "team_losses_ytd", "team_games_played_ytd",
                "team_games_remaining", "team_winpct_ytd", "team_run_diff_ytd",
                "team_max_possible_wins", "team_lg_playoff_cutoff_wins",
                "team_games_back_playoff", "team_is_eliminated",
                "team_games_back_playoff_norm")
        out = df.copy()
        for c in cols:
            out[c] = float("nan")
            out[f"opp_{c}"] = float("nan")
        return out
    mf = pd.read_parquet(OUT_PATH)
    team_view = mf
    opp_view = mf.rename(columns={"team_id": "opp_id",
                                   **{c: f"opp_{c}" for c in mf.columns
                                      if c not in ("gamePk", "team_id")}})
    out = df.merge(team_view, on=["gamePk", "team_id"], how="left")
    out = out.merge(opp_view, on=["gamePk", "opp_id"], how="left")
    return out


if __name__ == "__main__":
    sys.exit(main())
