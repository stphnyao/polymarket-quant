#!/usr/bin/env python3
"""Daily SC2 prediction emit. Paper-trade only for v0.

Loads sc2/data/historical/artifact.pkl, fetches today's active Polymarket
SC2 events, joins each to aligulac players, builds the 7 rating features,
predicts p_fund → iso → α/γ blend → BET/PASS decision, and appends rows
to sc2/data/paper_trades.csv.

Depth-aware sizing:
  Stake = bankroll × kelly_frac × kelly_fraction(p_my, fill)
  capped at min_stake floor AND at orderbook depth (best-ask × buffer)
  — never crosses more than DEPTH_BUDGET_CENTS of the book.

CLI:
    python3 sc2/scripts/predict_today.py
    python3 sc2/scripts/predict_today.py --dry-run         # don't write CSV
    python3 sc2/scripts/predict_today.py --no-discord
    python3 sc2/scripts/predict_today.py --bankroll 250    # override $100 BK
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
PAPER_CSV = ROOT / "data" / "paper_trades.csv"
ARTIFACT_PATH = DATA / "artifact.pkl"
MATCHES_PATH = DATA / "matches.parquet"
LOG_PATH = DATA / "predict_today.log"

# shared/ for the cross-sport primary-bets channel poster
for cand in (ROOT.parent / "shared", Path("/opt/shared")):
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))
try:
    import primary_bets as _primary_bets  # type: ignore
except Exception:
    _primary_bets = None   # graceful fallback if shared/ not on path
from clob import fetch_orderbook, best_ask  # type: ignore  # noqa: E402
from decision import decide as _decide  # type: ignore  # noqa: E402

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
UA = {"User-Agent": "polymarket-more-research/0.1 (sc2-paper)"}
TIMEOUT = 15

# Defaults — overridable via CLI / .env
BANKROLL_DEFAULT = 100.0
TAKER_BUFFER = 0.01    # how far above best-ask we're willing to pay (1¢)
EPS = 1e-9
DEPTH_BUDGET_CENTS = 3 # cap stake so we don't eat >3¢ of the book


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def _norm_tag(s) -> str:
    if s is None: return ""
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return "".join(c.lower() for c in s if c.isalnum())


def _to_unix(s: str) -> int:
    s = str(s).strip()
    if " " in s and "T" not in s:
        s = s.replace(" ", "T", 1)
    s = s.replace("Z", "+00:00")
    if s.endswith("+00"):
        s = s + ":00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.astimezone(timezone.utc).timestamp())


def load_player_ratings() -> dict[int, dict]:
    """Build a lookup of latest aligulac rating per player_id from
    matches.parquet. Used at predict time when we don't have a future
    match to read ratings from yet.

    Returns {player_id: {tag, main_race, rating, dev, tot_vp, tot_vt,
                          tot_vz, last_seen}}
    """
    df = pd.read_parquet(MATCHES_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "match_id"], kind="mergesort")

    # Each player appears in both p1 and p2 slots. Build a combined "last
    # seen rating per player" by walking through every match in order; the
    # final assignment is the most recent match for that player.
    seen: dict[int, dict] = {}
    for _, r in df[["p1_id", "p1_tag", "p1_main_race", "date",
                       "rt1_rating", "rt1_dev",
                       "rt1_tot_vp", "rt1_tot_vt", "rt1_tot_vz"]
                     ].dropna(subset=["rt1_rating"]).iterrows():
        seen[int(r.p1_id)] = {
            "tag": r.p1_tag, "main_race": r.p1_main_race,
            "rating": r.rt1_rating, "dev": r.rt1_dev,
            "tot_vp": r.rt1_tot_vp, "tot_vt": r.rt1_tot_vt,
            "tot_vz": r.rt1_tot_vz,
            "last_seen": r.date,
        }
    for _, r in df[["p2_id", "p2_tag", "p2_main_race", "date",
                       "rt2_rating", "rt2_dev",
                       "rt2_tot_vp", "rt2_tot_vt", "rt2_tot_vz"]
                     ].dropna(subset=["rt2_rating"]).iterrows():
        pid = int(r.p2_id)
        # Only overwrite if this is the most-recent match for this player
        if pid not in seen or r.date >= seen[pid]["last_seen"]:
            seen[pid] = {
                "tag": r.p2_tag, "main_race": r.p2_main_race,
                "rating": r.rt2_rating, "dev": r.rt2_dev,
                "tot_vp": r.rt2_tot_vp, "tot_vt": r.rt2_tot_vt,
                "tot_vz": r.rt2_tot_vz,
                "last_seen": r.date,
            }
    return seen


def find_player_by_tag(seen: dict, tag: str,
                         min_recent_days: int = 365
                         ) -> tuple[int, dict] | None:
    """Find the right player when multiple share a tag.

    Aligulac tags aren't unique — retired/amateur players can share a
    tag with current pros. The earlier heuristic ('highest player_id =
    newest') was wrong because aligulac assigns ids chronologically —
    LOWER id = longer career = usually the actual pro.

    Strategy: prefer the most-recently-active player among tag matches.
    - If anyone is active in the last `min_recent_days`, pick them.
    - Tie-break: highest rating (more likely the actual pro).
    - If nobody is active, fall back to the highest-rated tag-match.
    """
    tn = _norm_tag(tag)
    matches = [(pid, info) for pid, info in seen.items()
                  if _norm_tag(info["tag"]) == tn]
    if not matches:
        return None
    cutoff = pd.Timestamp.now() - pd.Timedelta(days=min_recent_days)
    recent = [(pid, info) for pid, info in matches
                if pd.Timestamp(info["last_seen"]) >= cutoff]
    pool = recent if recent else matches
    # Tie-break by highest rating (more likely the actual pro)
    pool.sort(key=lambda x: float(x[1]["rating"]), reverse=True)
    return pool[0]


def fetch_active_events() -> list[dict]:
    """Fetch open Polymarket SC2 match-winner events with gameStartTime
    within ±48h of now."""
    r = requests.get(f"{GAMMA}/events",
                        params={"tag_slug": "starcraft-2", "closed": "false",
                                  "limit": 100},
                        headers=UA, timeout=TIMEOUT)
    r.raise_for_status()
    raw = r.json() if isinstance(r.json(), list) else []
    now = int(datetime.now(timezone.utc).timestamp())
    out = []
    for ev in raw:
        slug = (ev.get("slug") or "")
        if not slug.startswith("sc2-"):
            continue
        # Find the match-winner market (same slug as event)
        market = None
        for m in (ev.get("markets") or []):
            if (m.get("slug") or "").lower() == slug.lower():
                market = m
                break
        if not market:
            continue
        outs = market.get("outcomes")
        if isinstance(outs, str):
            try: outs = json.loads(outs)
            except Exception: outs = []
        if len(outs) != 2:
            continue
        gst = market.get("gameStartTime")
        if not gst:
            continue
        try:
            gst_unix = _to_unix(gst)
        except Exception:
            continue
        # Only events starting between now-2h and now+7d. SC2 markets often
        # post 5-7 days ahead of tournament play (RSL Revival, GSL).
        if gst_unix < now - 2 * 3600 or gst_unix > now + 7 * 86400:
            continue
        tokens = market.get("clobTokenIds")
        if isinstance(tokens, str):
            try: tokens = json.loads(tokens)
            except Exception: tokens = []
        if len(tokens) != 2:
            continue
        out.append({
            "slug": slug,
            "outcomes": outs,
            "tokens": [str(t) for t in tokens],
            "gst_unix": gst_unix,
            "volumeNum": market.get("volumeNum") or 0.0,
        })
    return out


def feature_vector(p1: dict, p2: dict) -> dict:
    """Build the 7 rating features for the (p1, p2) ordered pair.
    For matchup rating we use main_race vs main_race (since PM doesn't
    declare per-match race picks pre-tip)."""
    p1_main = p1["main_race"]
    p2_main = p2["main_race"]
    def _mu(pl, opp_race):
        if opp_race == "P": v = pl["tot_vp"]
        elif opp_race == "T": v = pl["tot_vt"]
        elif opp_race == "Z": v = pl["tot_vz"]
        else: v = pl["rating"]
        return v if not pd.isna(v) else pl["rating"]
    rt1 = float(p1["rating"]); rt2 = float(p2["rating"])
    mu1 = float(_mu(p1, p2_main)); mu2 = float(_mu(p2, p1_main))
    return {
        "rt1_rating": rt1,
        "rt2_rating": rt2,
        "rating_diff": rt1 - rt2,
        "rt1_matchup_rating": mu1,
        "rt2_matchup_rating": mu2,
        "rating_diff_matchup": mu1 - mu2,
        "dev_max": float(max(p1["dev"], p2["dev"])),
    }


def discord_post(webhook: str, content: str, embeds: list | None = None):
    if not webhook: return
    try:
        body = {"content": content[:2000]}
        if embeds: body["embeds"] = embeds[:10]
        requests.post(webhook, json=body, timeout=10)
    except Exception as exc:
        log(f"  discord post failed: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bankroll", type=float, default=BANKROLL_DEFAULT)
    ap.add_argument("--dry-run", action="store_true",
                    help="Don't append to paper_trades.csv")
    ap.add_argument("--no-discord", action="store_true")
    args = ap.parse_args()

    log("=== predict_today START ===")
    # Load .env (Polymarket Discord webhook)
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
    webhook = (os.environ.get("SC2_DISCORD_WEBHOOK", "").strip()
                  if not args.no_discord else "")

    bundle = pickle.load(open(ARTIFACT_PATH, "rb"))
    feats = bundle["features"]
    iso = bundle["iso"]
    model = bundle["model"]
    a, g = bundle["alpha"], bundle["gamma"]
    cap = bundle["cap"]
    edge_thr = bundle["edge_threshold"]
    kelly = bundle["kelly_frac"]
    min_stake = bundle["min_stake"]
    log(f"  artifact: variant={bundle['variant']} α={a:+.3f} γ={g:+.3f} "
        f"trained_thru={bundle['trained_thru']} val_thru={bundle['val_thru']}")
    log(f"  policy: thr={edge_thr} kelly={kelly} min_stake=${min_stake}")

    ratings = load_player_ratings()
    log(f"  loaded ratings for {len(ratings):,} players")

    events = fetch_active_events()
    log(f"  fetched {len(events)} active SC2 events within ±48h")
    if not events:
        log("  no events to score; exiting")
        return 0

    rows = []
    embeds = []
    for ev in events:
        slug = ev["slug"]
        outs = ev["outcomes"]
        tokens = ev["tokens"]
        gst = datetime.fromtimestamp(ev["gst_unix"], tz=timezone.utc)

        p1_hit = find_player_by_tag(ratings, outs[0])
        p2_hit = find_player_by_tag(ratings, outs[1])
        if p1_hit is None or p2_hit is None:
            log(f"  SKIP {slug}: player lookup failed "
                f"(p1={outs[0]!r} hit={p1_hit is not None}, "
                f"p2={outs[1]!r} hit={p2_hit is not None})")
            continue
        p1_id, p1 = p1_hit
        p2_id, p2 = p2_hit
        # Canonical ordering: lower id = p1 (to match training)
        swap = p1_id > p2_id
        if swap:
            p1_id, p2_id = p2_id, p1_id
            p1, p2 = p2, p1
            outs = [outs[1], outs[0]]
            tokens = [tokens[1], tokens[0]]

        feat = feature_vector(p1, p2)
        X = np.array([[feat[c] for c in feats]])
        p_fund = float(model.predict_proba(X)[0, 1])
        p_cal = float(np.clip(iso.predict([p_fund])[0], 1 - cap, cap))

        # Fetch current orderbook on p1's token (we'll buy this side if BET HOME)
        book_p1 = fetch_orderbook(tokens[0])
        book_p2 = fetch_orderbook(tokens[1])
        if book_p1 is None or book_p2 is None:
            log(f"  SKIP {slug}: orderbook fetch failed")
            continue
        ask_p1 = best_ask(book_p1)
        ask_p2 = best_ask(book_p2)
        if ask_p1 is None or ask_p2 is None:
            log(f"  SKIP {slug}: empty book on one side")
            continue
        best_ask_p1, depth_p1 = ask_p1
        best_ask_p2, depth_p2 = ask_p2
        # Mid implied prob from the two asks. PM tokens are complementary;
        # the bid for token p1 ≈ 1 - ask for token p2 (roughly). Use the
        # midpoint of (best_ask_p1, 1 - best_ask_p2) as the market estimate.
        p_pm_p1 = float(np.clip(
            0.5 * (best_ask_p1 + (1.0 - best_ask_p2)), EPS, 1 - EPS))

        # Benter blend
        lf = a * logit(np.clip(p_cal, EPS, 1 - EPS))
        lm = g * logit(p_pm_p1)
        p_blend_p1 = float(np.clip(expit(lf + lm), EPS, 1 - EPS))
        edge = p_blend_p1 - p_pm_p1

        # Shared decision logic: legacy `edge_mid` gate + honest
        # `edge_vs_ask` gate + Kelly stake capped at depth fraction.
        # See shared/decision.py.
        d = _decide(
            p_blend_canonical=p_blend_p1, p_pm_canonical=p_pm_p1,
            best_ask_canonical=best_ask_p1, best_ask_opposite=best_ask_p2,
            depth_canonical_usd=depth_p1, depth_opposite_usd=depth_p2,
            bankroll=args.bankroll, edge_threshold=edge_thr,
            kelly_frac=kelly, min_stake=min_stake,
            taker_buffer=TAKER_BUFFER, depth_fraction=0.5,
            sides=("p1", "p2"),
        )
        decision = d.decision
        side = d.side
        fill = d.fill
        stake = d.stake
        depth_avail = d.depth_avail
        edge = d.edge_mid
        edge_vs_ask = d.edge_vs_ask

        row = {
            "decision_at_utc": datetime.now(timezone.utc).isoformat(),
            "pm_event_slug": slug,
            "match_date": gst.date().isoformat(),
            "gst_unix": ev["gst_unix"],
            "variant": bundle["variant"],
            "p1_id": p1_id, "p1_tag": p1["tag"], "p1_main_race": p1["main_race"],
            "p2_id": p2_id, "p2_tag": p2["tag"], "p2_main_race": p2["main_race"],
            "pm_outcome_p1": outs[0], "pm_outcome_p2": outs[1],
            "pm_token_p1": tokens[0], "pm_token_p2": tokens[1],
            "pm_volume_num": ev["volumeNum"],
            "best_ask_p1": best_ask_p1, "best_ask_p2": best_ask_p2,
            "depth_p1_usd": depth_p1, "depth_p2_usd": depth_p2,
            "p_fund": p_fund, "p_cal": p_cal,
            "p_pm_p1": p_pm_p1, "p_blend_p1": p_blend_p1,
            "edge": edge,
            "edge_vs_ask": edge_vs_ask,
            "alpha": a, "gamma": g,
            "decision": decision, "side": side,
            "fill": fill, "stake": stake,
            "kelly_frac": kelly, "bankroll": args.bankroll,
            "outcome": None, "pnl": None, "settled_at": None,
            "settle_source": None,
        }
        rows.append(row)

        # Discord embed (BET-only). Pack the model's REASONING into the
        # embed fields so a quick glance shows why we picked this side
        # (rating diffs, matchup, EV, depth caveat).
        if decision == "BET":
            tone = 0x2ecc71 if edge > 0 else 0xe74c3c
            # Per-side aligned values (always p_my-side is the "Pick")
            pick_name = outs[0] if side == "p1" else outs[1]
            opp_name  = outs[1] if side == "p1" else outs[0]
            pick_race = p1["main_race"] if side == "p1" else p2["main_race"]
            opp_race  = p2["main_race"] if side == "p1" else p1["main_race"]
            pick_rating = p1["rating"] if side == "p1" else p2["rating"]
            opp_rating  = p2["rating"] if side == "p1" else p1["rating"]
            # Per-matchup rating (pick's vs opp's race)
            def _mu(pl, opp_race):
                v = {"P": pl["tot_vp"], "T": pl["tot_vt"],
                       "Z": pl["tot_vz"]}.get(opp_race, pl["rating"])
                return v if not pd.isna(v) else pl["rating"]
            pick_mu = (_mu(p1, p2["main_race"]) if side == "p1"
                          else _mu(p2, p1["main_race"]))
            opp_mu  = (_mu(p2, p1["main_race"]) if side == "p1"
                          else _mu(p1, p2["main_race"]))
            matchup = f"{pick_race}v{opp_race}"
            p_my = p_blend_p1 if side == "p1" else (1 - p_blend_p1)
            p_pm_pick = p_pm_p1 if side == "p1" else (1 - p_pm_p1)
            # Honest EV per $1 bet at this fill
            ev_per_dollar = p_my * (1.0 / max(fill, 1e-3) - 1) - (1 - p_my)
            # Tipoff in user-readable form (UTC + relative)
            tip_dt = datetime.fromtimestamp(ev["gst_unix"], tz=timezone.utc)
            hours_to_tip = (ev["gst_unix"]
                                - datetime.now(timezone.utc).timestamp()) / 3600
            tip_str = (f"{tip_dt.strftime('%Y-%m-%d %H:%M UTC')}  "
                          f"(T-{hours_to_tip:.1f}h)")
            # Ask-sum diagnostic — flags wide-spread / thin markets
            ask_sum = best_ask_p1 + best_ask_p2
            depth_note = ""
            if ev["volumeNum"] < 50:
                depth_note = "  ⚠ very thin (lifetime vol < $50)"
            elif ev["volumeNum"] < 200:
                depth_note = "  ⚠ thin"
            # Honest economic edge: model_prob minus the ASK we'd actually
            # pay (this is what the bet's EV cares about). The cross-spread
            # "p_pm mid" in p_pm_pick is just a math construct and becomes
            # misleading when ask_sum is wide (e.g. 1.63 on thin markets).
            ask_pick = (best_ask_p1 if side == "p1" else best_ask_p2)
            edge_vs_ask = p_my - ask_pick   # honest break-even edge
            # Show the cross-spread "fair" mid only when the spread is
            # tight enough to be meaningful (ask_sum near 1).
            mid_str = (f"{p_pm_pick*100:.1f}%"
                          if ask_sum <= 1.05
                          else f"n/a (spread {ask_sum:.2f})")

            embeds.append({
                "title": f"[BET] {pick_name} ({pick_race}) "
                           f"vs {opp_name} ({opp_race})",
                "url": f"https://polymarket.com/event/{slug}",
                "description": (
                    f"**Pick {pick_name}** — stake **${stake:.2f}** @ "
                    f"fill **${fill:.2f}**  ·  EV **{ev_per_dollar:+.3f}/$**\n"
                    f"matchup: **{matchup}**  ·  tip: {tip_str}"
                ),
                "color": tone,
                "fields": [
                    {"name": "Model P(pick)", "inline": True,
                      "value": f"{p_my*100:.1f}%"},
                    {"name": "Break-even (ask)", "inline": True,
                      "value": f"{ask_pick*100:.1f}%"},
                    {"name": "Edge vs ask", "inline": True,
                      "value": f"{edge_vs_ask*100:+.1f} pts"},
                    {"name": f"Rating {pick_name}", "inline": True,
                      "value": f"{pick_rating:+.3f}"},
                    {"name": f"Rating {opp_name}", "inline": True,
                      "value": f"{opp_rating:+.3f}"},
                    {"name": "Δ rating", "inline": True,
                      "value": f"{(pick_rating - opp_rating):+.3f}"},
                    {"name": f"{matchup} ({pick_name})", "inline": True,
                      "value": f"{pick_mu:+.3f}"},
                    {"name": f"{matchup} ({opp_name})", "inline": True,
                      "value": f"{opp_mu:+.3f}"},
                    {"name": f"Δ {matchup}", "inline": True,
                      "value": f"{(pick_mu - opp_mu):+.3f}"},
                    {"name": "Asks (p1 / p2)", "inline": True,
                      "value": f"${best_ask_p1:.2f} / ${best_ask_p2:.2f} "
                                 f"(sum {ask_sum:.2f})"},
                    {"name": "Cross-spread mid", "inline": True,
                      "value": mid_str},
                    {"name": "Depth (pick side)", "inline": True,
                      "value": f"${depth_avail:.2f}"},
                    {"name": "Lifetime vol", "inline": True,
                      "value": f"${ev['volumeNum']:.2f}{depth_note}"},
                ],
                "footer": {
                    "text": f"variant={bundle['variant']}  "
                              f"α={a:+.2f}  γ={g:+.2f}  "
                              f"Kelly×{kelly}  BK ${args.bankroll:.0f}"
                },
            })

            # Cross-sport primary-bets channel (PRIMARY_BETS_DISCORD_WEBHOOK).
            # Same gate as the sport's own embed: only post BETs that
            # passed the threshold + depth + min-stake checks. Builds a
            # compact feature block so the operator sees model reasoning.
            if _primary_bets is not None and not args.no_discord:
                feat_block = (
                    f"matchup: {matchup}\n"
                    f"rating {pick_name}: {pick_rating:+.3f}  "
                    f"({matchup}: {pick_mu:+.3f})\n"
                    f"rating {opp_name}:  {opp_rating:+.3f}  "
                    f"({matchup}: {opp_mu:+.3f})\n"
                    f"Δ rating: {pick_rating - opp_rating:+.3f}  "
                    f"Δ {matchup}: {pick_mu - opp_mu:+.3f}\n"
                    f"ask {pick_name}: ${ask_pick:.2f}  "
                    f"depth: ${depth_avail:.2f}  "
                    f"vol: ${ev['volumeNum']:.2f}"
                )
                try:
                    _primary_bets.post_primary_bet(
                        sport="sc2",
                        team=pick_name, opp=opp_name,
                        p_blend=p_my,
                        p_market=ask_pick,
                        edge=edge_vs_ask,
                        stake=stake, fill=fill, side=side,
                        variant_tag=bundle["variant"],
                        kelly_frac=kelly,
                        pm_event_slug=slug,
                        feature_block=feat_block,
                        refit_at=ARTIFACT_PATH,
                        n_rows=bundle.get("n_cal"),
                        footer_extra=f"thr=|edge|≥{edge_thr}",
                    )
                except Exception as exc:
                    log(f"  primary_bets post failed: {exc}")

        log(f"  {slug:<40} {decision:<4} "
            f"{(side or '-'):<3} p_blend={p_blend_p1:.3f} "
            f"p_pm={p_pm_p1:.3f} edge={edge:+.3f} stake=${stake:.2f}")

    if not args.dry_run and rows:
        # Append to paper_trades.csv (create with header if new)
        new_file = not PAPER_CSV.exists()
        with PAPER_CSV.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if new_file:
                w.writeheader()
            for row in rows:
                w.writerow(row)
        log(f"  wrote {len(rows)} rows → {PAPER_CSV.name}")

    n_bet = sum(1 for r in rows if r["decision"] == "BET")
    n_pass = sum(1 for r in rows if r["decision"] == "PASS")
    log(f"  summary: {n_bet} BET, {n_pass} PASS, {len(rows)} total")

    if webhook and embeds:
        summary = (f"[paper-sc2] slate {datetime.now(timezone.utc).date()}: "
                     f"{n_bet} BET (of {len(rows)} events)")
        discord_post(webhook, summary, embeds=embeds)

    log("=== predict_today DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
