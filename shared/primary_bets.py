"""Cross-sport 'BETs only' Discord channel poster.

When `PRIMARY_BETS_DISCORD_WEBHOOK` is set, each sport's predict_today
calls `post_primary_bet(...)` for every qualifying BET so a single
channel sees all live bet decisions in one place — distinct from each
sport's own per-variant / per-channel pings.

Gate rules (enforced at the call site, not here):
  - MLB: variant D only
  - NBA: all BETs (one variant)
  - WNBA: all BETs (one variant)
  - Tennis: all BETs (already gated to WTA Clay deployment slice)
  - LoL: deploy-league BETs (LCK / LCP / EWC per project policy)

Embed shape:
  - Sport-colored stripe + emoji + variant tag in title
  - Clickable Polymarket event URL on the title (when slug provided)
  - Polymarket-curated event image as thumbnail (when image_url provided)
  - p_blend / p_market / edge / fill / stake / side / kelly fields
  - "paper-{sport}" footer + optional context
"""
from __future__ import annotations

import os
import sys
from typing import Optional

import requests


WEBHOOK_ENV = "PRIMARY_BETS_DISCORD_WEBHOOK"
TIMEOUT = 10.0

SPORT_COLORS = {
    "mlb":    0x1e90ff,   # blue
    "nba":    0xfd6f00,   # orange
    "wnba":   0xff5a93,   # pink
    "tennis": 0xffcc33,   # yellow
    "lol":    0xc084fc,   # purple
    "sc2":    0x4dd8ff,   # cyan — matches dashboard sidebar accent
}
SPORT_EMOJI = {
    "mlb":    "⚾",
    "nba":    "🏀",
    "wnba":   "🏀",
    "tennis": "🎾",
    "lol":    "🎮",
    "sc2":    "🛸",
}


def _fmt_signed(v: Optional[float], fmt: str = "+.3f") -> str:
    if v is None:
        return "—"
    return format(v, fmt)


def _fmt(v: Optional[float], fmt: str = ".3f") -> str:
    if v is None:
        return "—"
    return format(v, fmt)


def _pacific_tz():
    """America/Los_Angeles (handles PST/PDT transitions automatically).

    Falls back to a fixed UTC-8 offset if zoneinfo data isn't available
    (very rare — the system tzdata package would have to be missing).
    """
    import datetime
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo("America/Los_Angeles")
    except Exception:
        return datetime.timezone(datetime.timedelta(hours=-8), name="PST")


def _format_refit_at(value) -> Optional[str]:
    """Normalize an artifact refit timestamp to 'YYYY-MM-DD HH:MM PT'.

    Operator prefers Pacific Time over UTC for readability. Uses
    America/Los_Angeles so PST/PDT auto-toggle with DST. Suffix is
    rendered as 'PST' or 'PDT' depending on the date.

    Accepts ISO-8601 strings ('2026-05-12T23:25:54+00:00', date-only
    'YYYY-MM-DD'), Path objects (use file mtime), or epoch floats.
    Returns None if value can't be parsed — caller drops the footer
    line rather than emitting a malformed timestamp.
    """
    import datetime
    if value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            dt = datetime.datetime.fromtimestamp(value, _pacific_tz())
            return dt.strftime("%Y-%m-%d %H:%M ") + dt.strftime("%Z")
        except (OSError, OverflowError, ValueError):
            return None
    if hasattr(value, "stat"):
        try:
            return _format_refit_at(value.stat().st_mtime)
        except OSError:
            return None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        # Date-only — accept as-is (no TZ info anyway).
        if len(s) == 10 and s[4] == "-" and s[7] == "-":
            return s
        try:
            dt = datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=datetime.timezone.utc)
            dt_pt = dt.astimezone(_pacific_tz())
            return dt_pt.strftime("%Y-%m-%d %H:%M ") + dt_pt.strftime("%Z")
        except ValueError:
            return s   # fall back to raw value
    return None


def post_primary_bet(*, sport: str, team: str, opp: str,
                       p_blend: float, p_market: float,
                       edge: float, stake: float, fill: float,
                       side: Optional[str] = None,
                       variant_tag: Optional[str] = None,
                       kelly_frac: Optional[float] = None,
                       pm_event_slug: Optional[str] = None,
                       pm_image_url: Optional[str] = None,
                       pm_url_override: Optional[str] = None,
                       feature_block: Optional[str] = None,
                       refit_at=None,
                       n_rows: Optional[int] = None,
                       footer_extra: str = "",
                       webhook_env: str = WEBHOOK_ENV) -> bool:
    """Post a single BET embed to the cross-sport primary channel.

    `feature_block`: optional pre-formatted multiline string showing the
    model's input features (team vs opponent comparison). Each sport
    already builds this for its own per-channel embed; pass the same
    string through to surface it in the primary channel too. Discord
    caps field values at 1024 chars — anything longer is truncated.

    `refit_at`: ISO-8601 timestamp string OR pathlib.Path to the artifact
    file (its mtime will be used). Surfaced in the footer as "refit
    YYYY-MM-DD HH:MM UTC" so the operator can tell at a glance whether
    α/γ are stale.

    `n_rows`: panel/calibration-row count that produced the current α/γ.
    Surfaced in the footer as "n=NNN" — small n in a sport like NBA
    (<300) flags that the recalibration is noisy and α/γ may not be
    stable yet.

    Returns True if posted, False if skipped (no webhook configured) or
    failed. Failures are logged to stderr but never raise — a primary-
    channel outage must not block the sport's own posting path.
    """
    webhook = os.environ.get(webhook_env, "").strip()
    if not webhook:
        # Quiet skip — operator probably doesn't have the channel yet.
        return False

    color = SPORT_COLORS.get(sport, 0x808080)
    emoji = SPORT_EMOJI.get(sport, "•")
    tag = sport.upper() + (f"-{variant_tag}" if variant_tag else "")
    title = f"{emoji} [{tag}] BET {team} vs {opp}"

    fields: list[dict] = [
        {"name": "p_blend",  "value": f"`{_fmt(p_blend)}`",  "inline": True},
        {"name": "p_market", "value": f"`{_fmt(p_market)}`", "inline": True},
        {"name": "edge",     "value": f"`{_fmt_signed(edge)}`", "inline": True},
        {"name": "fill",     "value": f"`{_fmt(fill)}`",    "inline": True},
        {"name": "stake",    "value": f"`${_fmt(stake, '.2f')}`",
            "inline": True},
    ]
    if side:
        fields.append({"name": "side", "value": f"`{side}`", "inline": True})
    if kelly_frac is not None:
        fields.append({"name": "kelly",
                          "value": f"`{_fmt(kelly_frac, '.3f')}`",
                          "inline": True})
    if feature_block:
        # Discord field-value cap is 1024. Truncate with marker so the
        # operator sees that content was cut.
        block = feature_block.strip()
        if len(block) > 1020:
            block = block[:1016] + "\n…"
        fields.append({"name": "model inputs",
                          "value": block, "inline": False})

    footer_bits = [f"paper-{sport}"]
    if footer_extra:
        footer_bits.append(footer_extra)
    refit_str = _format_refit_at(refit_at)
    if refit_str:
        footer_bits.append(f"refit {refit_str}")
    if n_rows is not None:
        footer_bits.append(f"n={n_rows}")
    embed: dict = {
        "title": title[:256],
        "color": color,
        "fields": fields,
        "footer": {"text": " · ".join(footer_bits)[:2048]},
    }
    pm_url = pm_url_override or (
        f"https://polymarket.com/event/{pm_event_slug}"
        if pm_event_slug else None)
    if pm_url:
        embed["url"] = pm_url
    if pm_image_url:
        embed["thumbnail"] = {"url": pm_image_url}

    try:
        r = requests.post(webhook, json={"embeds": [embed]}, timeout=TIMEOUT)
        if not r.ok:
            print(f"  [primary-bets] {tag} {team} {r.status_code}: "
                  f"{r.text[:200]}", file=sys.stderr)
            return False
        print(f"  [primary-bets] posted {tag} {team} vs {opp} "
              f"→ {r.status_code}", file=sys.stderr)
        return True
    except Exception as exc:
        print(f"  [primary-bets] {tag} {team} err: {exc}",
              file=sys.stderr)
        return False
