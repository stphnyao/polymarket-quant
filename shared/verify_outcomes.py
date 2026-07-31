"""Verify each settled BET's recorded W/L vs Polymarket's resolved outcome.

For each sport, derives the gamma event slug, looks it up in the cached
gamma_events.json (falls back to the live gamma-api), and compares.

Reports mismatches (recorded W on something PM resolved as L, etc.) and
flags unverifiable rows (slug not in cache + API miss, market not yet
resolved on PM, etc.).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import pandas as pd
import requests

GAMMA = "https://gamma-api.polymarket.com"
UA = {"User-Agent": "paper-trade-audit/1.0"}

# MLB Stats API abbrev → Polymarket slug abbrev
MLB_TO_PM = {
    "AZ": "ari", "ARI": "ari",
    "ATL": "atl", "BAL": "bal", "BOS": "bos", "CHC": "chc",
    "CHW": "cws", "CWS": "cws", "CIN": "cin", "CLE": "cle",
    "COL": "col", "DET": "det", "HOU": "hou", "KC": "kc",
    "LAA": "laa", "LAD": "lad", "MIA": "mia", "MIL": "mil",
    "MIN": "min", "NYM": "nym", "NYY": "nyy", "OAK": "oak",
    "PHI": "phi", "PIT": "pit", "SD": "sd", "SDP": "sd",
    "SEA": "sea", "SF": "sf", "SFG": "sf", "STL": "stl",
    "TB": "tb", "TBR": "tb", "TEX": "tex", "TOR": "tor",
    "WSH": "wsh", "WAS": "wsh", "ATH": "ath",
}

CACHES = {
    "mlb":    "/opt/paper-mlb/data/historical/gamma_events.json",
    "nba":    "/opt/paper-rapm/data/historical/gamma_events.json",
    "wnba":   "/opt/paper-wnba/data/historical/gamma_events.json",
    "tennis": "/opt/paper-tennis/data/historical/gamma_events.json",
    "lol":    "/opt/paper-lol/data/historical/gamma_events.json",
}

TRADES = {
    "mlb":    "/opt/paper-mlb/data/paper_trades.csv",
    "nba":    "/opt/paper-rapm/data/paper_trades.csv",
    "wnba":   "/opt/paper-wnba/data/paper_trades.csv",
    "tennis": "/opt/paper-tennis/data/paper_trades.csv",
    "lol":    "/opt/paper-lol/data/paper_trades.csv",
}


def load_cache(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception as e:
        print(f"  ! failed to load {path}: {e}", file=sys.stderr)
        return {}


def gamma_lookup_live(slug: str) -> dict | None:
    """Fallback: hit gamma-api by event slug."""
    try:
        r = requests.get(f"{GAMMA}/events", params={"slug": slug},
                            headers=UA, timeout=10)
        if r.ok:
            j = r.json()
            if isinstance(j, list) and j:
                return j[0]
    except Exception:
        pass
    return None


def extract_winner_outcome(event: dict) -> tuple[int | None, list | None, str]:
    """Return (winning_index, outcomes_list, status).

    status ∈ {"resolved", "open", "no_market", "no_outcomes",
              "parse_error", "closed_no_winner"}.
    """
    mkts = event.get("markets") or []
    if not mkts:
        return None, None, "no_market"
    m = mkts[0]
    closed = bool(m.get("closed"))
    outcomes_raw = m.get("outcomes")
    prices_raw = m.get("outcomePrices")
    if not outcomes_raw or not prices_raw:
        return None, None, "no_outcomes"
    try:
        outcomes = json.loads(outcomes_raw) if isinstance(outcomes_raw, str) else outcomes_raw
        prices = json.loads(prices_raw) if isinstance(prices_raw, str) else prices_raw
    except Exception:
        return None, None, "parse_error"
    if not closed:
        return None, outcomes, "open"
    winner_idx = None
    for i, p in enumerate(prices):
        try:
            if float(p) >= 0.99:
                winner_idx = i; break
        except Exception:
            continue
    if winner_idx is None:
        return None, outcomes, "closed_no_winner"
    return winner_idx, outcomes, "resolved"


def derive_slug(sport: str, row) -> str | None:
    """Derive the gamma event slug for a trade row."""
    if sport == "mlb":
        away = MLB_TO_PM.get(str(row.get("away_abbr", "")).upper())
        home = MLB_TO_PM.get(str(row.get("home_abbr", "")).upper())
        if not away or not home:
            return None
        return f"mlb-{away}-{home}-{row['game_date']}"
    if sport == "nba":
        return (f"nba-{str(row['opp_abbr']).lower()}-"
                  f"{str(row['team_abbr']).lower()}-{row['game_date']}"
                  if str(row.get("side", "")) == "home"
                  else f"nba-{str(row['team_abbr']).lower()}-"
                       f"{str(row['opp_abbr']).lower()}-{row['game_date']}")
    if sport == "wnba":
        return f"wnba-{str(row['away']).lower()}-{str(row['home']).lower()}-{row['game_date']}"
    if sport == "tennis":
        return row.get("pm_event_slug") or None
    if sport == "lol":
        return row.get("slug") or None
    return None


def our_side_ordinal(sport: str, row) -> int | None:
    """Map our side string to PM outcomes index (0 or 1).

    Polymarket sport-event slugs are `{sport}-{first}-{second}-{date}`,
    and `outcomes[0]` corresponds to `first`, `outcomes[1]` to `second`.

    MLB/NBA/WNBA slugs: away-home → side=away → 0, side=home → 1.
    Tennis/LoL: predict-time ordering is preserved → side=p1/team_a → 0.
    """
    side = str(row.get("side", "")).lower()
    if sport in ("mlb", "nba", "wnba"):
        if side == "away": return 0
        if side == "home": return 1
    if sport == "tennis":
        if side == "p1": return 0
        if side == "p2": return 1
    if sport == "lol":
        if side == "team_a": return 0
        if side == "team_b": return 1
    return None


def our_side_label(sport: str, row) -> str:
    """Human-readable label for our side, just for the mismatch report."""
    if sport == "mlb":
        return f"{row.get('home_abbr')} (home)" if row.get("side") == "home" else f"{row.get('away_abbr')} (away)"
    if sport == "nba":
        return f"{row.get('team_abbr')} (home)" if row.get("side") == "home" else f"{row.get('team_abbr')} (away)"
    if sport == "wnba":
        return f"{row.get('home')} (home)" if row.get("side") == "home" else f"{row.get('away')} (away)"
    if sport == "tennis":
        return f"{row.get('p1_pm_name')} (p1)" if row.get("side") == "p1" else f"{row.get('p2_pm_name')} (p2)"
    if sport == "lol":
        return f"{row.get('team_a_name')} (team_a)" if row.get("side") == "team_a" else f"{row.get('team_b_name')} (team_b)"
    return "?"


def settled_filter(df: pd.DataFrame, sport: str) -> pd.DataFrame:
    if sport in ("mlb", "nba", "tennis"):
        if "decision" not in df.columns or "outcome" not in df.columns:
            return df.iloc[0:0]
        return df[(df["decision"] == "BET")
                    & df["outcome"].isin(["W", "L"])]
    if sport == "wnba":
        if "decision" not in df.columns or "won" not in df.columns:
            return df.iloc[0:0]
        return df[(df["decision"] == "BET") & df["won"].notna()]
    if sport == "lol":
        if "bet" not in df.columns or "won" not in df.columns:
            return df.iloc[0:0]
        return df[(df["bet"].fillna(0).astype(int) == 1)
                    & df["won"].notna()]
    return df.iloc[0:0]


def recorded_outcome(sport: str, row) -> str:
    """Normalize to 'W'/'L'."""
    if sport in ("mlb", "nba", "tennis"):
        return row["outcome"]
    return "W" if int(row["won"]) == 1 else "L"


def main():
    use_live = "--live" in sys.argv
    overall = {"checked": 0, "match": 0, "mismatch": 0, "no_market": 0, "open": 0}
    mismatches: list[dict] = []
    unverified: list[dict] = []
    for sport, csv_path in TRADES.items():
        p = Path(csv_path)
        if not p.exists():
            continue
        df = pd.read_csv(p)
        settled = settled_filter(df, sport)
        if not len(settled):
            print(f"\n=== {sport.upper()} — 0 settled BETs to verify")
            continue
        cache = load_cache(CACHES[sport])
        print(f"\n=== {sport.upper()} — {len(settled)} settled BETs to verify")
        per_sport = {"match": 0, "mismatch": 0, "no_market": 0, "open": 0}
        for _, row in settled.iterrows():
            slug = derive_slug(sport, row)
            if not slug:
                per_sport["no_market"] += 1; continue
            # --live: skip cache entirely, always hit gamma fresh
            if use_live:
                ev = gamma_lookup_live(slug); time.sleep(0.1)
            else:
                ev = cache.get(slug)
            if ev is None:
                per_sport["no_market"] += 1
                unverified.append({"sport": sport, "slug": slug,
                                       "reason": "slug_not_found"})
                continue
            winner_idx, outcomes, status = extract_winner_outcome(ev)
            if status == "open":
                per_sport["open"] += 1
                unverified.append({"sport": sport, "slug": slug,
                                       "reason": "market_open"})
                continue
            if winner_idx is None:
                per_sport["no_market"] += 1
                unverified.append({"sport": sport, "slug": slug,
                                       "reason": status})
                continue
            our_idx = our_side_ordinal(sport, row)
            if our_idx is None:
                per_sport["no_market"] += 1; continue
            pm_says = "W" if our_idx == winner_idx else "L"
            ours = recorded_outcome(sport, row)
            if pm_says == ours:
                per_sport["match"] += 1
            else:
                per_sport["mismatch"] += 1
                mismatches.append({
                    "sport": sport,
                    "slug": slug,
                    "our_side": our_side_label(sport, row),
                    "pm_outcomes": outcomes,
                    "pm_winner_idx": winner_idx,
                    "pm_winner": outcomes[winner_idx] if outcomes else None,
                    "recorded": ours,
                    "pm_says": pm_says,
                })
        overall["checked"] += sum(per_sport.values())
        overall["match"] += per_sport["match"]
        overall["mismatch"] += per_sport["mismatch"]
        overall["no_market"] += per_sport["no_market"]
        overall["open"] += per_sport["open"]
        print(f"  match={per_sport['match']}  mismatch={per_sport['mismatch']}"
                f"  no_market={per_sport['no_market']}  open={per_sport['open']}")

    print("\n========== overall ==========")
    for k, v in overall.items():
        print(f"  {k:11} {v}")
    if mismatches:
        print("\n--- mismatches ---")
        for m in mismatches:
            print(f"  [{m['sport']}] {m['slug']}: we backed {m['our_side']!r}, "
                    f"PM resolved {m['pm_winner']!r} → recorded {m['recorded']} "
                    f"but PM says {m['pm_says']}")
    if unverified:
        print("\n--- unverified ---")
        for u in unverified:
            print(f"  [{u['sport']}] {u['slug']} → {u['reason']}")


if __name__ == "__main__":
    main()
