"""Check Polymarket outcomes for every LoL BET and backfill.

LoL CSV: slug (matches gamma event slug), team_a_name/team_b_name,
         side ∈ {team_a, team_b}, bet (1/0), won (NaN/0/1), pnl, stake, fill.
"""
from __future__ import annotations

import json
import sys
import time
import pandas as pd
import requests

GAMMA = "https://gamma-api.polymarket.com"
UA = {"User-Agent": "paper-trade-audit/1.0"}
CSV = "/opt/paper-lol/data/paper_trades.csv"


def lookup_event(slug: str) -> dict | None:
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


def _name_match(needle: str, hay: str) -> bool:
    if not needle or not hay: return False
    n = str(needle).lower().strip()
    h = str(hay).lower().strip()
    if not n or not h: return False
    if n == h or n in h or h in n: return True
    n_toks = set(n.split())
    h_toks = set(h.split())
    return bool(n_toks & h_toks)


def resolve(event: dict, a_name: str, b_name: str
              ) -> tuple[int | None, list | None, str]:
    """Pick the moneyline market matching both team names; return its winner."""
    mkts = event.get("markets") or []
    if not mkts: return None, None, "no_market"
    chosen = None
    for m in mkts:
        try:
            outcomes = json.loads(m.get("outcomes") or "[]")
        except Exception:
            continue
        if len(outcomes) != 2:
            continue
        labels = [str(o).lower() for o in outcomes]
        hit_a = any(_name_match(a_name, lab) for lab in labels)
        hit_b = any(_name_match(b_name, lab) for lab in labels)
        if hit_a and hit_b:
            chosen = m
            break
    if chosen is None:
        m = mkts[0]
        try:
            outcomes = json.loads(m.get("outcomes") or "[]")
        except Exception:
            outcomes = []
        return None, outcomes, "wrong_market"
    closed = bool(chosen.get("closed"))
    try:
        outcomes = json.loads(chosen.get("outcomes") or "[]")
        prices = json.loads(chosen.get("outcomePrices") or "[]")
    except Exception:
        return None, None, "parse_error"
    if not closed:
        return None, outcomes, "open"
    for i, p in enumerate(prices):
        try:
            if float(p) >= 0.99:
                return i, outcomes, "resolved"
        except Exception: pass
    return None, outcomes, "closed_no_winner"


def main():
    apply = "--apply" in sys.argv
    df = pd.read_csv(CSV)
    bets = df[df["bet"].fillna(0).astype(int) == 1].copy()
    print(f"loaded {len(bets)} LoL BETs\n")

    counts = {"resolved": 0, "open": 0, "no_market": 0, "no_slug": 0,
                 "wrong_market": 0, "no_winner": 0, "already_settled": 0}
    updates: list[tuple[int, int, float]] = []
    rows: list[dict] = []

    for idx, row in bets.iterrows():
        if pd.notna(row.get("won")):
            counts["already_settled"] += 1
            continue
        slug = row.get("slug")
        if pd.isna(slug) or not slug:
            counts["no_slug"] += 1
            continue
        ev = lookup_event(slug)
        time.sleep(0.1)
        if ev is None:
            counts["no_market"] += 1
            rows.append({"slug": slug,
                           "matchup": f"{row['team_a_name']} vs {row['team_b_name']} → {row['side']}",
                           "status": "no_market"})
            continue
        winner_idx, outcomes, status = resolve(
            ev, row.get("team_a_name"), row.get("team_b_name"))
        if status in ("open", "wrong_market", "no_market"):
            counts[status] += 1
            rows.append({"slug": slug,
                           "matchup": f"{row['team_a_name']} vs {row['team_b_name']} → {row['side']}",
                           "status": status,
                           "alt": outcomes})
            continue
        if winner_idx is None:
            counts["no_winner"] += 1
            continue
        a_idx = next((i for i, o in enumerate(outcomes)
                          if _name_match(row.get("team_a_name"), o)), None)
        if a_idx is None:
            counts["wrong_market"] += 1
            continue
        our_idx = a_idx if str(row["side"]).lower() == "team_a" else (1 - a_idx)
        we_won = (our_idx == winner_idx)
        verdict = 1 if we_won else 0
        stake = float(row.get("stake") or 0)
        fill = float(row.get("fill") or 0)
        if we_won and fill > 0:
            pnl = stake / fill - stake
        else:
            pnl = -stake if stake > 0 else 0
        counts["resolved"] += 1
        rows.append({
            "slug": slug,
            "matchup": f"{row['team_a_name']} vs {row['team_b_name']} → {row['side']}",
            "status": "resolved",
            "winner": outcomes[winner_idx] if outcomes else "?",
            "verdict": "W" if we_won else "L", "pnl": round(pnl, 4),
            "stake": stake,
        })
        updates.append((idx, verdict, round(pnl, 4)))

    print("=== counts ===")
    for k, v in counts.items():
        print(f"  {k:16} {v}")

    print(f"\n=== detail ({len(rows)} rows) ===")
    for r in rows:
        if r["status"] == "resolved":
            print(f"  {r['matchup']:55} winner={r['winner']:25} {r['verdict']} pnl=${r['pnl']:+.2f} (stake ${r['stake']:.2f})")
        elif r["status"] == "wrong_market":
            print(f"  {r['matchup']:55} → wrong_market (alt: {r.get('alt')})")
        else:
            print(f"  {r['matchup']:55} → {r['status']}")

    if apply and updates:
        for idx, won, pnl in updates:
            df.at[idx, "won"] = won
            df.at[idx, "pnl"] = pnl
        df.to_csv(CSV, index=False)
        print(f"\n>>> WROTE {len(updates)} updates to {CSV}")
    elif updates:
        print(f"\n(dry-run; pass --apply to write {len(updates)} updates)")


if __name__ == "__main__":
    main()
