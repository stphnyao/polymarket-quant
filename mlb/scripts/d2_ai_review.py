#!/usr/bin/env python3
"""AI review of each D2 BET candidate before placement.

INFORM-ONLY: posts a DeepSeek-generated assessment of each fresh D2
BET to Discord. Does NOT block d2_auto_trade. Acts as a sanity-check
layer that a human can read in real time, alongside the model's own
decision and the regime-gate verdict.

Uses DeepSeek-chat (V3) via the OpenAI-compatible SDK plus Tavily
for live web research. DeepSeek doesn't have a server-side web_search
tool, so we orchestrate the agent loop manually: the model emits
tool_calls, we call Tavily, feed results back, repeat until the model
emits the final JSON.

Cost: ~$0.05/slate at 6 BETs (vs ~$2.50 on Anthropic Sonnet 4.6).

Inputs collected per bet (the model's own data + live web research):
  * Confirmed lineups + scratches (web via Tavily)
  * Recent news / injuries / suspensions last 48h (web)
  * Weather forecast at venue (web)
  * Polymarket order book depth (CLOB)
  * Model feature values + edge (from paper_trades row)

Output per bet (posted as Discord embed):
  * verdict: CONFIRM / CAUTION / VETO  — informational only
  * red_flags (things that should make us pause)
  * yellow_flags (mild concerns)
  * one-paragraph summary
  * sources cited by the model

Logged to /opt/paper-mlb/data/d2_ai_reviews.csv for audit.

Wired into run_pretip.sh after predict_today + before d2_auto_trade so
the embed lands before the (potential) live fill.

Env vars required (sourced via /opt/paper-mlb/.env):
  DEEPSEEK_API_KEY          — DeepSeek auth (api.deepseek.com)
  TAVILY_API_KEY            — Tavily auth (api.tavily.com)
  MLB_AI_REVIEW_WEBHOOK     — Discord webhook for review embeds
                              (falls back to MLB_LIVE_DISCORD_WEBHOOK)
  MLB_DISABLE_AI_REVIEW=1   — kill switch (default off)
  MLB_AI_REVIEW_MODEL       — override default model (optional)
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

PAPER_CSV = "/opt/paper-mlb/data/paper_trades.csv"
REVIEW_CSV = "/opt/paper-mlb/data/d2_ai_reviews.csv"
FRESH_ROW_MAX_AGE_MIN = 60
DEFAULT_MODEL = "deepseek-chat"
MODEL = os.environ.get("MLB_AI_REVIEW_MODEL", DEFAULT_MODEL)
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
MAX_TOKENS = 2048
MAX_WEB_SEARCHES = 12        # cap tool calls per bet (broader research)
MAX_AGENT_ITERATIONS = 16    # cap full LLM round trips per bet
TAVILY_URL = "https://api.tavily.com/search"
TAVILY_TIMEOUT = 15.0
DEEPSEEK_TIMEOUT = 120.0

KILL_SWITCH = os.environ.get("MLB_DISABLE_AI_REVIEW", "0") == "1"
WEBHOOK = (os.environ.get("MLB_AI_REVIEW_WEBHOOK", "")
           or os.environ.get("MLB_LIVE_DISCORD_WEBHOOK", ""))


def discord_post(title: str, description: str, color: int,
                  fields: Optional[list] = None,
                  url: Optional[str] = None) -> None:
    """Post one embed with 429 retry. Title becomes clickable if url
    is provided."""
    if not WEBHOOK:
        return
    try:
        sys.path.insert(0, "/opt/shared")
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent
                                / "shared"))
        from discord_post import post_embed as _post_embed
        _post_embed(WEBHOOK, title=title, description=description,
                    color=color, url=url, fields=fields)
    except Exception as exc:
        print(f"[discord] post failed: {exc}", file=sys.stderr)


def _pm_event_url(token_id: str) -> Optional[str]:
    """Look up the Polymarket event slug for a token via gamma-api and
    return a clickable URL. Returns None if unresolvable."""
    try:
        import urllib.request, urllib.parse
        qs = urllib.parse.urlencode({"clob_token_ids": token_id})
        url = f"https://gamma-api.polymarket.com/markets?{qs}"
        req = urllib.request.Request(url,
                                       headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as r:
            data = json.loads(r.read())
        if not data:
            return None
        m = data[0] if isinstance(data, list) else data
        # Each market has events[] with slug; prefer event slug
        events = m.get("events") or []
        if events and isinstance(events, list):
            slug = events[0].get("slug")
            if slug:
                return f"https://polymarket.com/event/{slug}"
        # Fallback: market-level slug
        slug = m.get("slug")
        if slug:
            return f"https://polymarket.com/market/{slug}"
    except Exception:
        pass
    return None


def _orderbook_summary(token_id: str) -> str:
    """Pull a brief PM orderbook health summary for the AI to consider.

    Polymarket CLOB /book sort convention (confirmed empirically
    2026-05-26):
      - bids: ascending price (worst → best); best_bid = bids[-1]
      - asks: descending price (worst → best); best_ask = asks[-1]
    Earlier version read bids[0]/asks[0] which gave the WORST prices
    and made tight markets look like 0.01/0.99 spreads. The AI then
    flagged 'empty book' on healthy markets — bad data → bad verdict.
    """
    try:
        import urllib.request, urllib.parse
        qs = urllib.parse.urlencode({"token_id": token_id})
        url = f"https://clob.polymarket.com/book?{qs}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as r:
            data = json.loads(r.read())
        bids = data.get("bids", [])
        asks = data.get("asks", [])
        if not bids and not asks:
            return "empty / one-sided book"
        # Sort defensively (don't rely on server ordering)
        bid_prices = sorted(float(b["price"]) for b in bids)
        ask_prices = sorted(float(a["price"]) for a in asks)
        best_bid = bid_prices[-1] if bid_prices else 0.0
        best_ask = ask_prices[0] if ask_prices else 1.0
        spread = best_ask - best_bid
        # Depth at the top 5 levels nearest to each side's best
        top5_bids = sorted(bids, key=lambda b: float(b["price"]),
                            reverse=True)[:5]
        top5_asks = sorted(asks, key=lambda a: float(a["price"]))[:5]
        bid_depth = sum(float(b.get("size", 0)) for b in top5_bids)
        ask_depth = sum(float(a.get("size", 0)) for a in top5_asks)
        last_trade = data.get("last_trade_price")
        last_str = f" last_trade={float(last_trade):.3f}" if last_trade else ""
        return (f"best_bid={best_bid:.3f} best_ask={best_ask:.3f} "
                f"spread={spread:.3f} "
                f"top5_bid_depth={bid_depth:.0f} "
                f"top5_ask_depth={ask_depth:.0f}{last_str}")
    except Exception as exc:
        return f"orderbook fetch failed: {exc}"


PROMPT_TEMPLATE = """You are reviewing a baseball moneyline bet that a
quantitative model wants to place on Polymarket. Your job is to do real-time
research and identify whether anything has changed since the model scored
this game that should make us pause or pass.

## Bet details
- Game date: {game_date}
- Matchup: {away_abbr} @ {home_abbr}
- We are betting: {bet_team} ({side})
- Model probability our side wins: {p_my:.3f}
- Polymarket probability our side wins: {p_market:.3f}
- Edge (model vs market): {edge:+.3f}
- Stake: ${stake:.2f}
- Starting pitcher (home): {home_sp}
- Starting pitcher (away): {away_sp}
- Polymarket order book RIGHT NOW: {book_summary}

## Research tasks
Search the web and verify:

1. **Confirmed lineups and starting pitchers** — are {home_sp} and {away_sp}
   still confirmed to start? Has either team posted today's lineup, and is
   any star hitter missing from it? (Search: "{home_abbr} lineup
   {game_date}", "{away_abbr} lineup {game_date}", "MLB confirmed
   pitchers {game_date}")
2. **Injuries / scratches / suspensions in last 48h** for either team,
   especially anything that wasn't in the model's feature data.
3. **Weather at the venue** for game time today — wind direction & speed,
   rain probability, temperature. Strong wind out / very hot conditions
   change run expectations.
4. **Any other news** that might shift the prior — bullpen overuse last
   few days, manager comments, team in turmoil, travel/timezone issues.

## Output format (STRICT)

You MUST do all the web research FIRST via tool calls. Then in your
FINAL message — after no more tool calls are needed — respond with
ONLY a JSON object (no narration, no markdown fences, no DSML, no
explanation text). The JSON must conform to this exact shape:

{{
  "verdict": "CONFIRM" | "CAUTION" | "VETO",
  "confidence": 0.0 to 1.0,
  "red_flags": ["short bullet", ...],
  "yellow_flags": ["short bullet", ...],
  "weather": "one-line summary or 'roof'/'indoor'",
  "lineups_confirmed": true | false | "partial",
  "summary": "2-3 sentence assessment for a human operator",
  "sources": ["url1", "url2", ...]
}}

Verdict guide:
- CONFIRM: lineups confirmed, no red flags, model edge looks defensible
- CAUTION: minor concern (one hitter rested, weather borderline, light news)
- VETO: serious issue (ace pitcher scratched, lineup missing 2+ stars,
        rain delay imminent, fresh major news that flips the matchup)

You have a budget of up to 12 web searches. Use as many as you need
to verify lineups, pitchers, injuries, weather, and recent news with
confidence — but don't burn searches on tangential trivia. Cite
sources for any concrete claim.

REMINDER: The final message must start with `{{` and end with `}}` —
nothing else."""


def _tavily_keys() -> list[str]:
    """Collect all configured Tavily keys. Primary is TAVILY_API_KEY;
    additional fallback keys live in TAVILY_API_KEY_2 / _3 / _4 etc.
    Returns the deduped, non-empty list preserving env-var order."""
    keys = []
    seen = set()
    primary = os.environ.get("TAVILY_API_KEY", "").strip()
    if primary and primary not in seen:
        keys.append(primary)
        seen.add(primary)
    # Numbered fallbacks
    i = 2
    while True:
        v = os.environ.get(f"TAVILY_API_KEY_{i}", "").strip()
        if not v:
            break
        if v not in seen:
            keys.append(v)
            seen.add(v)
        i += 1
        if i > 10:
            break
    return keys


def tavily_search(query: str, max_results: int = 5) -> dict:
    """Call Tavily and return its structured results dict. Tavily is
    LLM-friendly: returns ready-to-feed snippets, not raw HTML.

    Rotates through TAVILY_API_KEY, TAVILY_API_KEY_2, TAVILY_API_KEY_3...
    on 401/403/429 + any network error. First successful key wins.

    Returns {"results": [...], "answer": str} or {"error": str}.
    """
    import requests
    keys = _tavily_keys()
    if not keys:
        return {"error": "no TAVILY_API_KEY* configured"}
    last_err = "unknown"
    for idx, key in enumerate(keys, 1):
        try:
            r = requests.post(
                TAVILY_URL,
                json={
                    "api_key": key,
                    "query": query,
                    "search_depth": "basic",
                    "max_results": max_results,
                    "include_answer": False,
                },
                timeout=TAVILY_TIMEOUT,
            )
            # Retry-worthy: auth (401/403) + rate-limit (429) + 5xx
            if r.status_code in (401, 403, 429) or r.status_code >= 500:
                last_err = (f"key #{idx} got HTTP {r.status_code}: "
                            f"{r.text[:120]}")
                print(f"  [tavily] {last_err} — trying next key",
                      file=sys.stderr)
                continue
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            last_err = f"key #{idx} raised {type(exc).__name__}: {exc}"
            print(f"  [tavily] {last_err} — trying next key",
                  file=sys.stderr)
            continue
    return {"error": f"all {len(keys)} Tavily keys failed; last: {last_err}"}


def _compact_search_results(data: dict, max_chars_per_snippet: int = 400,
                             max_results: int = 5) -> str:
    """Squeeze Tavily output into the smallest representation the LLM
    can still reason on. Keeps URLs (so the model can cite) + content."""
    if data.get("error"):
        return f"[search error: {data['error']}]"
    results = (data.get("results") or [])[:max_results]
    if not results:
        return "[no results]"
    lines = []
    for r in results:
        title = (r.get("title") or "")[:120]
        content = (r.get("content") or "")[:max_chars_per_snippet]
        url = r.get("url") or ""
        lines.append(f"- [{title}]\n  {content}\n  URL: {url}")
    return "\n".join(lines)


TOOLS_SPEC = [{
    "type": "function",
    "function": {
        "name": "web_search",
        "description": ("Search the web for current information. Use for "
                        "today's MLB lineups, scratches, injuries, suspensions, "
                        "weather forecasts at the venue, and any news in the "
                        "last 48 hours. Returns top 5 results with snippets "
                        "and URLs you can cite."),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Concise search query. Example: "
                                   "'Detroit Tigers starting pitcher May 26 2026'",
                },
            },
            "required": ["query"],
        },
    },
}]


def _strip_json_fences(txt: str) -> str:
    txt = txt.strip()
    if txt.startswith("```"):
        txt = txt.split("```")[1]
        if txt.startswith("json"):
            txt = txt[4:]
        txt = txt.strip()
    return txt


def _extract_balanced_json(txt: str) -> Optional[dict]:
    """Find the first balanced {...} substring and parse it. Used when
    the model wraps JSON in narrative prose."""
    depth = 0
    start = -1
    for i, ch in enumerate(txt):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                try:
                    return json.loads(txt[start:i + 1])
                except Exception:
                    start = -1
    return None


def review_one_bet(client, row: dict) -> dict:
    """Agentic tool loop: DeepSeek emits search queries, we call Tavily,
    feed results back, repeat until the model returns its final JSON."""
    book = _orderbook_summary(str(row["token_id"]).split(".")[0])
    side = row["side"]
    if side == "home":
        bet_team, p_my, p_market = row["home_abbr"], row["p_blend_home"], row["p_pm_home"]
    else:
        bet_team = row["away_abbr"]
        p_my = 1 - float(row["p_blend_home"])
        p_market = 1 - float(row["p_pm_home"])
    prompt = PROMPT_TEMPLATE.format(
        game_date=row["game_date"],
        away_abbr=row["away_abbr"], home_abbr=row["home_abbr"],
        bet_team=bet_team, side=side.upper(),
        p_my=float(p_my), p_market=float(p_market),
        edge=float(row.get("edge_home", 0)) * (1 if side == "home" else -1),
        stake=float(row["stake"]),
        home_sp=row.get("home_sp", "TBD") or "TBD",
        away_sp=row.get("away_sp", "TBD") or "TBD",
        book_summary=book,
    )

    messages = [{"role": "user", "content": prompt}]
    t0 = time.time()
    n_searches = 0
    total_in_tok = 0
    total_out_tok = 0
    last_text = ""
    forced_final = False
    for iteration in range(MAX_AGENT_ITERATIONS):
        # When the search budget is exhausted, force the model to
        # finalize: strip tools AND inject an explicit directive once.
        # DeepSeek-chat emits weird DSML markup if it can't tool-call —
        # giving it explicit JSON-only guidance fixes that.
        tools_arg = TOOLS_SPEC if n_searches < MAX_WEB_SEARCHES else None
        tool_choice = "auto" if tools_arg else None
        if tools_arg is None and not forced_final:
            messages.append({
                "role": "user",
                "content": ("You have completed your research budget "
                            f"({n_searches} searches). Do NOT call any more "
                            "tools. Respond NOW with ONLY the final JSON "
                            "object specified in the original task. No "
                            "prose, no markdown fences, no DSML markup — "
                            "just the raw JSON starting with { and ending "
                            "with }."),
            })
            forced_final = True
        try:
            kwargs = {
                "model": MODEL,
                "messages": messages,
                "max_tokens": MAX_TOKENS,
                "timeout": DEEPSEEK_TIMEOUT,
            }
            if tools_arg is not None:
                kwargs["tools"] = tools_arg
                kwargs["tool_choice"] = tool_choice
            resp = client.chat.completions.create(**kwargs)
        except Exception as exc:
            return {"verdict": "ERROR",
                    "summary": f"DeepSeek call failed: {exc}",
                    "elapsed_s": round(time.time() - t0, 1),
                    "n_searches": n_searches,
                    "input_tokens": total_in_tok,
                    "output_tokens": total_out_tok,
                    "raw": last_text}
        try:
            total_in_tok += int(resp.usage.prompt_tokens)
            total_out_tok += int(resp.usage.completion_tokens)
        except Exception:
            pass
        msg = resp.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None) or []
        if not tool_calls:
            last_text = msg.content or ""
            break
        # Append assistant message (must include tool_calls per spec)
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [{
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name,
                             "arguments": tc.function.arguments},
            } for tc in tool_calls],
        })
        # Execute each tool call + append result
        for tc in tool_calls:
            if tc.function.name != "web_search":
                tool_out = f"[unknown tool: {tc.function.name}]"
            else:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except Exception:
                    args = {}
                query = (args.get("query") or "").strip()
                if not query:
                    tool_out = "[empty query]"
                else:
                    n_searches += 1
                    raw = tavily_search(query)
                    tool_out = _compact_search_results(raw)
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": tool_out[:8000],
            })

    elapsed = round(time.time() - t0, 1)
    txt = _strip_json_fences(last_text)
    verdict = None
    try:
        verdict = json.loads(txt)
    except Exception:
        verdict = _extract_balanced_json(txt)
    if verdict is None:
        verdict = {"verdict": "PARSE_ERROR", "summary": last_text[:500]}
    verdict["elapsed_s"] = elapsed
    verdict["n_searches"] = n_searches
    verdict["input_tokens"] = total_in_tok
    verdict["output_tokens"] = total_out_tok
    verdict["raw"] = last_text
    return verdict


def post_review_embed(row: dict, verdict: dict) -> None:
    v = verdict.get("verdict", "UNKNOWN")
    color = {
        "CONFIRM": 0x2ecc71, "CAUTION": 0xf1c40f,
        "VETO": 0xe74c3c, "ERROR": 0x95a5a6,
        "PARSE_ERROR": 0x95a5a6,
    }.get(v, 0x3498db)
    side = row["side"].upper()
    bet_team = row["home_abbr"] if row["side"] == "home" else row["away_abbr"]
    matchup = f"{row['away_abbr']} @ {row['home_abbr']}"
    title = f"🤖 AI Review · {matchup} {side} ({bet_team}) · {v}"
    # Resolve Polymarket event URL for clickable embed title
    pm_url = _pm_event_url(str(row.get("token_id", "")).split(".")[0])
    red = verdict.get("red_flags") or []
    yellow = verdict.get("yellow_flags") or []
    fields = [
        {"name": "Summary",
         "value": (verdict.get("summary") or "n/a")[:1024],
         "inline": False},
        {"name": "Bet",
         "value": (f"`stake=${float(row['stake']):.2f}` "
                   f"`edge={float(row.get('edge_home', 0)) * (1 if row['side']=='home' else -1):+.3f}` "
                   f"`p_my={float(row['p_blend_home']) if row['side']=='home' else 1-float(row['p_blend_home']):.3f}` "
                   f"`p_pm={float(row['p_pm_home']) if row['side']=='home' else 1-float(row['p_pm_home']):.3f}`"),
         "inline": False},
    ]
    if red:
        fields.append({"name": "🚨 Red flags",
                       "value": "\n".join(f"• {x}" for x in red[:6])[:1024],
                       "inline": False})
    if yellow:
        fields.append({"name": "⚠ Yellow flags",
                       "value": "\n".join(f"• {x}" for x in yellow[:6])[:1024],
                       "inline": False})
    weather = verdict.get("weather")
    lineups = verdict.get("lineups_confirmed")
    if weather or lineups is not None:
        fields.append({"name": "Context",
                       "value": (f"weather: {weather or 'n/a'}\n"
                                 f"lineups confirmed: {lineups}"),
                       "inline": False})
    sources = verdict.get("sources") or []
    if sources:
        src_lines = []
        for s in sources[:5]:
            src_lines.append(f"• {str(s)[:120]}")
        fields.append({"name": "Sources",
                       "value": "\n".join(src_lines)[:1024],
                       "inline": False})
    desc_parts = [f"`took {verdict.get('elapsed_s', '?')}s`",
                  f"`conf {verdict.get('confidence', 0):.2f}`",
                  f"`{verdict.get('n_searches', 0)} searches`"]
    if "input_tokens" in verdict:
        desc_parts.append(f"`{verdict['input_tokens']}+{verdict['output_tokens']} tok`")
    desc = " · ".join(desc_parts)
    if pm_url:
        desc = f"[→ open Polymarket market]({pm_url})\n" + desc
    discord_post(title=title, description=desc, color=color,
                  fields=fields, url=pm_url)


def append_review_row(row: dict, verdict: dict) -> None:
    out = {
        "reviewed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "game_date": row["game_date"],
        "gamePk": row.get("gamePk", ""),
        "matchup": f"{row['away_abbr']}@{row['home_abbr']}",
        "side": row["side"],
        "stake": row["stake"],
        "verdict": verdict.get("verdict", ""),
        "confidence": verdict.get("confidence", ""),
        "red_flags": json.dumps(verdict.get("red_flags") or [])[:1000],
        "yellow_flags": json.dumps(verdict.get("yellow_flags") or [])[:1000],
        "summary": (verdict.get("summary") or "")[:500],
        "weather": (verdict.get("weather") or "")[:200],
        "lineups_confirmed": str(verdict.get("lineups_confirmed", "")),
        "sources": json.dumps(verdict.get("sources") or [])[:1000],
        "elapsed_s": verdict.get("elapsed_s", ""),
        "n_searches": verdict.get("n_searches", ""),
        "input_tokens": verdict.get("input_tokens", ""),
        "output_tokens": verdict.get("output_tokens", ""),
        "model": MODEL,
    }
    new_file = not Path(REVIEW_CSV).exists()
    with open(REVIEW_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out.keys()))
        if new_file:
            w.writeheader()
        w.writerow(out)


def main() -> int:
    if KILL_SWITCH:
        print("[d2_ai_review] SKIP — MLB_DISABLE_AI_REVIEW=1",
              file=sys.stderr)
        return 0
    if not os.environ.get("DEEPSEEK_API_KEY"):
        print("[d2_ai_review] SKIP — DEEPSEEK_API_KEY missing",
              file=sys.stderr)
        return 0
    if not _tavily_keys():
        print("[d2_ai_review] SKIP — no TAVILY_API_KEY* configured",
              file=sys.stderr)
        return 0
    if not Path(PAPER_CSV).exists():
        print(f"[d2_ai_review] no paper_trades at {PAPER_CSV}", file=sys.stderr)
        return 0

    df = pd.read_csv(PAPER_CSV)
    df["logged_at"] = pd.to_datetime(df["logged_at"], utc=True,
                                       errors="coerce")
    cutoff = pd.Timestamp.now("UTC") - pd.Timedelta(
        minutes=FRESH_ROW_MAX_AGE_MIN)
    fresh = df[
        (df["logged_at"] >= cutoff)
        & (df["variant"] == "D2")
        & (df["decision"] == "BET")
        & (df["snapshot"] == "pretip")
        & (df["stake"].astype(float) > 0)
    ].copy()
    if not len(fresh):
        print("[d2_ai_review] no fresh D2 BETs to review", file=sys.stderr)
        return 0

    # Each pretip run logs a NEW row per game (same gamePk + side, fresh
    # logged_at). The fresh-row window catches multiple of those. Collapse
    # to one row per (game_date, gamePk, side) — keep the most recent.
    fresh = (fresh.sort_values("logged_at")
                  .drop_duplicates(subset=["game_date", "gamePk", "side"],
                                   keep="last"))

    # Already-reviewed dedupe by (game_date, gamePk, side) — both
    # against the persistent CSV AND in-memory as we work through
    # this batch (defense-in-depth in case CSV append is delayed).
    reviewed = set()
    if Path(REVIEW_CSV).exists():
        try:
            prev = pd.read_csv(REVIEW_CSV)
            for _, r in prev.iterrows():
                reviewed.add((str(r["game_date"]), str(r["gamePk"]),
                              str(r["side"])))
        except Exception:
            pass

    to_review = []
    for _, r in fresh.iterrows():
        key = (str(r["game_date"]), str(r["gamePk"]), str(r["side"]))
        if key in reviewed:
            print(f"  [{r['away_abbr']}@{r['home_abbr']}] {r['side']}: "
                  f"already reviewed, skip", file=sys.stderr)
            continue
        to_review.append(r)
    if not to_review:
        print("[d2_ai_review] all fresh BETs already reviewed", file=sys.stderr)
        return 0

    print(f"[d2_ai_review] reviewing {len(to_review)} D2 BETs with "
          f"{MODEL} + Tavily ...", file=sys.stderr)
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"],
                     base_url=DEEPSEEK_BASE_URL)

    for r in to_review:
        matchup = f"{r['away_abbr']}@{r['home_abbr']}"
        print(f"  [{matchup}] {r['side']} stake=${float(r['stake']):.2f} "
              f"... ", end="", file=sys.stderr, flush=True)
        v = review_one_bet(client, r.to_dict())
        print(f"-> {v.get('verdict')} ({v.get('elapsed_s', '?')}s)",
              file=sys.stderr)
        post_review_embed(r.to_dict(), v)
        append_review_row(r.to_dict(), v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
