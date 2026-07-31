"""Discord webhook poster with 429 retry-with-backoff.

The pretip pipeline can post 20-50 embeds in a few seconds (each
variant × each game). Discord's per-webhook rate limit kicks in and
returns 429 with a `retry_after` field (in seconds, fractional).
Without retry, those embeds are silently dropped.

This helper:
  - Posts via requests, returns (ok: bool, status_code: int, n_embeds: int)
  - On 429: sleeps r.json()['retry_after'] + small jitter, retries
  - On 5xx: exponential backoff (1s, 2s, 4s) + retry
  - Caps total retries to MAX_RETRIES (default 5)
  - Logs the retry path to stderr so an operator can see what happened
  - Safe-no-op when webhook is empty / None

Used by:
  - mlb/scripts/predict_today.py (BET/PASS embeds, biggest 429 risk)
  - mlb/scripts/d2_auto_trade.py
  - mlb/scripts/d2_ai_review.py
  - mlb/scripts/d12_auto_trade.py
  - shared/primary_bets.py
"""
from __future__ import annotations
import json
import random
import sys
import time
from typing import Any, Optional

import requests

MAX_RETRIES = 5
MAX_TOTAL_WAIT = 30.0   # cap cumulative sleep across retries (seconds)
DEFAULT_TIMEOUT = 10.0


def post(webhook: str, body: dict, *,
         timeout: float = DEFAULT_TIMEOUT,
         max_retries: int = MAX_RETRIES,
         verbose: bool = True) -> tuple[bool, int, int]:
    """POST `body` to `webhook`, retrying on 429 (rate limit) + 5xx.

    Returns (ok, status_code, n_embeds_attempted). On total failure
    (all retries exhausted), returns (False, last_status, n_embeds).
    Never raises — failure to post must not crash the caller.
    """
    if not webhook:
        return False, 0, 0
    n_embeds = len(body.get("embeds") or [])
    total_wait = 0.0
    last_status = 0
    for attempt in range(max_retries + 1):
        try:
            r = requests.post(webhook, json=body, timeout=timeout)
        except Exception as exc:
            if verbose:
                print(f"  discord post raised {type(exc).__name__}: {exc}",
                      file=sys.stderr)
            return False, 0, n_embeds
        last_status = r.status_code
        if r.ok:
            if verbose:
                print(f"  discord posted {n_embeds} embed(s) "
                      f"({len(json.dumps(body))} bytes) → {r.status_code}",
                      file=sys.stderr)
            return True, r.status_code, n_embeds
        # 429: rate limited — respect Retry-After + retry_after JSON field
        if r.status_code == 429:
            wait = 1.0
            try:
                payload = r.json()
                wait = float(payload.get("retry_after", 1.0))
            except Exception:
                try:
                    wait = float(r.headers.get("Retry-After", 1.0))
                except Exception:
                    wait = 1.0
            # Small jitter to avoid synchronized retries
            wait = wait + random.uniform(0.05, 0.25)
            if total_wait + wait > MAX_TOTAL_WAIT:
                if verbose:
                    print(f"  discord 429: would-sleep {wait:.2f}s would "
                          f"exceed cap {MAX_TOTAL_WAIT}s — giving up "
                          f"(attempt {attempt + 1})", file=sys.stderr)
                return False, r.status_code, n_embeds
            if verbose:
                print(f"  discord 429: sleeping {wait:.2f}s then retry "
                      f"(attempt {attempt + 1}/{max_retries + 1})",
                      file=sys.stderr)
            time.sleep(wait)
            total_wait += wait
            continue
        # 5xx: server-side, exponential backoff
        if 500 <= r.status_code < 600 and attempt < max_retries:
            wait = min(2.0 ** attempt, 8.0) + random.uniform(0.05, 0.5)
            if total_wait + wait > MAX_TOTAL_WAIT:
                break
            if verbose:
                print(f"  discord {r.status_code}: backoff {wait:.2f}s "
                      f"(attempt {attempt + 1}/{max_retries + 1})",
                      file=sys.stderr)
            time.sleep(wait)
            total_wait += wait
            continue
        # 4xx other than 429: don't retry, malformed body or bad webhook
        if verbose:
            print(f"  discord post {r.status_code}: {r.text[:200]}",
                  file=sys.stderr)
        return False, r.status_code, n_embeds
    if verbose:
        print(f"  discord post: exhausted {max_retries + 1} attempts "
              f"(last status {last_status})", file=sys.stderr)
    return False, last_status, n_embeds


def post_embed(webhook: str, *, title: str, description: str,
                color: int, url: Optional[str] = None,
                fields: Optional[list] = None,
                timeout: float = DEFAULT_TIMEOUT) -> bool:
    """Convenience wrapper for the common single-embed case."""
    embed: dict[str, Any] = {"title": title[:256],
                              "description": description[:4000],
                              "color": color}
    if url:
        embed["url"] = url
    if fields:
        embed["fields"] = fields[:25]
    ok, _, _ = post(webhook, {"embeds": [embed]}, timeout=timeout)
    return ok
