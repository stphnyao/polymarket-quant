"""Tiny Discord webhook helper shared by paper-trade scripts.

Reads the webhook from PAPER_DISCORD_WEBHOOK first, then falls back to
COUNTRYSIDE_DISCORD_WEBHOOK (so we can reuse the existing channel on the
VPS without a separate setup). No-op when neither is set.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any

import requests

WEBHOOK = (os.environ.get("PAPER_DISCORD_WEBHOOK")
           or os.environ.get("COUNTRYSIDE_DISCORD_WEBHOOK")
           or "")
PREFIX = os.environ.get("PAPER_DISCORD_PREFIX", "[paper-rapm]")


def post(content: str, embeds: list[dict[str, Any]] | None = None,
         timeout: float = 10.0) -> None:
    if not WEBHOOK:
        # Print so an operator can tell post-was-attempted-and-suppressed
        # vs. post-never-ran when grepping logs.
        print("[discord] no webhook configured — skipped", file=sys.stderr)
        return
    body: dict[str, Any] = {"content": f"{PREFIX} {content}"[:2000]}
    n_embeds = 0
    if embeds:
        body["embeds"] = embeds[:10]
        n_embeds = len(body["embeds"])
    try:
        r = requests.post(WEBHOOK, json=body, timeout=timeout)
        if not r.ok:
            print(f"[discord] post {r.status_code}: {r.text[:200]}", file=sys.stderr)
        else:
            # Affirmative success log so we don't have to infer
            # "it worked" from absence-of-error.
            print(f"[discord] posted {n_embeds} embed(s) → {r.status_code}",
                  file=sys.stderr)
    except Exception as exc:
        print(f"[discord] post failed: {exc}", file=sys.stderr)


def _f(v, fmt: str = ".3f") -> str:
    """Format a possibly-NaN value compactly."""
    try:
        if v is None:
            return "—"
        x = float(v)
        if x != x:  # NaN
            return "—"
        return format(x, fmt)
    except (TypeError, ValueError):
        return "—"


def format_feature_block(team: str, opp: str,
                            feature_row: dict | None) -> str:
    """Side-by-side NBA feature comparison block (code-fenced).

    Reused by both the per-game Discord embed and the cross-sport
    primary-bets channel so an operator sees the same model-input
    breakdown in either channel.
    """
    if not feature_row:
        return ""
    r = feature_row
    lines = [
        "```",
        f"             {team:>7}   {opp:>7}",
        f"marg  20g    {_f(r.get('rolling_margin_20'),'+.1f'):>7}   {_f(r.get('opp_rolling_margin_20'),'+.1f'):>7}",
        f"marg  velo   {_f(r.get('rolling_margin_velocity'),'+.2f'):>7}   {_f(r.get('opp_rolling_margin_velocity'),'+.2f'):>7}",
        f"PPG   off    {_f(r.get('rolling_ppg_off'),'.1f'):>7}   {_f(r.get('opp_rolling_ppg_off'),'.1f'):>7}",
        f"PPG   def    {_f(r.get('rolling_ppg_def'),'.1f'):>7}   {_f(r.get('opp_rolling_ppg_def'),'.1f'):>7}",
        f"eFG          {_f(r.get('rolling_efg')):>7}   {_f(r.get('opp_rolling_efg')):>7}",
        f"prev NR      {_f(r.get('prev_net_rating'),'+.1f'):>7}   {_f(r.get('opp_prev_net_rating'),'+.1f'):>7}",
        f"KF strength  {_f(r.get('kf_strength_team'),'+.2f'):>7}   {_f(r.get('kf_strength_opp'),'+.2f'):>7}",
        f"  uncert.    {_f(r.get('kf_uncertainty_team'),'.2f'):>7}   {_f(r.get('kf_uncertainty_opp'),'.2f'):>7}",
        f"RAPM imp     {_f(r.get('rapm_lineup_impact'),'+.2f'):>7}   {_f(r.get('opp_rapm_lineup_impact'),'+.2f'):>7}",
        f"  active     {_f(r.get('rapm_n_active'),'.0f'):>7}   {_f(r.get('opp_rapm_n_active'),'.0f'):>7}",
        f"rest (d)     {_f(r.get('rest_days'),'.0f'):>7}   {_f(r.get('opp_rest_days'),'.0f'):>7}",
        f"b2b          {_f(r.get('is_b2b'),'.0f'):>7}   {'   —':>7}",
        "```",
    ]
    return "\n".join(lines)


def bet_embed(*, side: str, team: str, opp: str, p_blend: float, p_pm: float,
              fill: float, edge: float, kelly_frac: float, stake: float,
              p_raw: float, p_cal: float, game_date: str,
              feature_row: dict | None = None,
              snapshot: str = "manual",
              prior: tuple[str, float, float] | None = None,
              pass_reason: str | None = None
              ) -> dict[str, Any]:
    """Rich BET/PASS embed.

    `snapshot` labels which intra-day check this is (overnight/morning/pretip).
    `prior` is (prev_snapshot_label, prev_p_pm, prev_p_blend) — when present,
    the embed shows the price drift since that earlier snapshot.
    `pass_reason` is a short human-readable explanation surfaced on PASS rows
    so we can see why the bet was rejected.
    """
    is_bet = stake >= 0.50
    color = 0x2ECC71 if is_bet else 0x95A5A6
    badge = "BET" if is_bet else "PASS"
    side_tag = "(home)" if side == "home" else "(away)"
    snap_tag = f"[{snapshot}]" if snapshot != "manual" else ""
    title = f"{snap_tag} {badge}  {team} {side_tag} vs {opp}".strip()
    description = (f"**edge** `{edge:+.3f}`  ·  "
                   f"**stake** `${stake:.2f}`  ·  "
                   f"**Kelly frac** `{kelly_frac:.3f}` "
                   f"_(0.15 of full)_")
    if pass_reason:
        description = f"_{pass_reason}_\n" + description
    if prior is not None:
        prev_snap, prev_pm, prev_blend = prior
        d_pm = p_pm - prev_pm
        d_bl = p_blend - prev_blend
        description += (f"\n_vs `{prev_snap}`:_  "
                        f"PM `{prev_pm:.3f} → {p_pm:.3f}` (`{d_pm:+.3f}`)  ·  "
                        f"blend `{prev_blend:.3f} → {p_blend:.3f}` (`{d_bl:+.3f}`)")

    fields: list[dict[str, Any]] = [
        {"name": "p_market", "value": f"`{p_pm:.3f}`", "inline": True},
        {"name": "p_blend",  "value": f"`{p_blend:.3f}`", "inline": True},
        {"name": "raw → cal", "value": f"`{p_raw:.3f}` → `{p_cal:.3f}`", "inline": True},
    ]

    if feature_row:
        r = feature_row
        block = format_feature_block(team, opp, feature_row)
        if block:
            fields.append({"name": "model inputs (rolling + RAPM + KF)",
                           "value": block, "inline": False})

        # Pre-game injuries — surface OUT and flagged players if any.
        team_outs = r.get("team_outs") or []
        opp_outs  = r.get("opp_outs")  or []
        team_unc  = r.get("team_uncertain") or []
        opp_unc   = r.get("opp_uncertain")  or []
        if team_outs or opp_outs or team_unc or opp_unc:
            inj_lines = []
            for label, who, outs, unc, lost in [
                (team, team, team_outs, team_unc, r.get("rapm_lost_team", 0)),
                (opp,  opp,  opp_outs,  opp_unc,  r.get("rapm_lost_opp",  0)),
            ]:
                parts = []
                if outs:
                    delta = f" (`-{lost:.0f}` rapm)" if lost > 0 else ""
                    parts.append(f"OUT: {', '.join(outs)}{delta}")
                if unc:
                    parts.append(f"flagged: {', '.join(unc)}")
                if parts:
                    inj_lines.append(f"`{label:<4}`  " + "  ·  ".join(parts))
            if inj_lines:
                fields.append({"name": "pre-game injuries (ESPN)",
                               "value": "\n".join(inj_lines), "inline": False})
        # Diffs (this side perspective)
        diffs = (
            f"`prev_NR`  {_f(r.get('prev_net_rating_diff'),'+.2f')}   "
            f"`KF`  {_f(r.get('kf_strength_diff'),'+.2f')}   "
            f"`RAPM`  {_f(r.get('rapm_lineup_diff'),'+.2f')}   "
            f"`rest`  {_f(r.get('rest_diff'),'+.0f')}"
        )
        fields.append({"name": "team − opp diffs", "value": diffs, "inline": False})

    fields.append({"name": "fill (mid + 1¢ taker)", "value": f"`{fill:.3f}`", "inline": True})

    return {"title": title, "color": color, "description": description,
            "fields": fields, "footer": {"text": f"game {game_date}"}}


def retrain_embed(*, rapm_n_old: int, rapm_n_new: int,
                  movers_up: list[tuple[str, float, float]],
                  movers_dn: list[tuple[str, float, float]],
                  alpha_old: float, alpha_new: float,
                  gamma_old: float, gamma_new: float,
                  n_train_old: int, n_train_new: int,
                  cal_max_old: str, cal_max_new: str,
                  ) -> dict[str, Any]:
    """Diff embed posted after the weekly RAPM + model retrain."""
    def fmt_movers(items, sign):
        if not items:
            return "—"
        return "\n".join(f"`{n:<22}`  `{old:>+5.2f} → {new:>+5.2f}` "
                         f"(`{new - old:+.2f}`)"
                         for n, old, new in items[:6])

    fields = [
        {"name": "RAPM",
         "value": (f"`{rapm_n_old}` → `{rapm_n_new}` players "
                   f"(`{rapm_n_new - rapm_n_old:+d}`)"),
         "inline": False},
        {"name": "↑ risers (top 6)", "value": fmt_movers(movers_up, "+"), "inline": False},
        {"name": "↓ fallers (top 6)", "value": fmt_movers(movers_dn, "-"), "inline": False},
        {"name": "α (gate slope)",
         "value": f"`{alpha_old:+.3f}` → `{alpha_new:+.3f}`  "
                  f"(`{alpha_new - alpha_old:+.3f}`)",
         "inline": True},
        {"name": "γ (market weight)",
         "value": f"`{gamma_old:+.3f}` → `{gamma_new:+.3f}`  "
                  f"(`{gamma_new - gamma_old:+.3f}`)",
         "inline": True},
        {"name": "train rows",
         "value": f"`{n_train_old}` → `{n_train_new}`  "
                  f"(`{n_train_new - n_train_old:+d}`)",
         "inline": True},
        {"name": "trained-thru",
         "value": f"`{cal_max_old}` → `{cal_max_new}`",
         "inline": False},
    ]
    return {"title": "🔁 Weekly retrain", "color": 0x9B59B6, "fields": fields,
            "footer": {"text": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())}}


def settle_embed(*, n_settled: int, n_pending: int, total_pnl: float,
                 total_stake: float, win_rate: float, sharpe: float
                 ) -> dict[str, Any]:
    color = 0x2ECC71 if total_pnl >= 0 else 0xE74C3C
    fields = [
        {"name": "settled / pending", "value": f"{n_settled} / {n_pending}", "inline": True},
        {"name": "win rate", "value": f"{win_rate:.1%}", "inline": True},
        {"name": "PnL",      "value": f"${total_pnl:+.2f}", "inline": True},
        {"name": "staked",   "value": f"${total_stake:.2f}", "inline": True},
        {"name": "PnL/$",    "value": f"{(total_pnl/total_stake) if total_stake else 0:+.4f}", "inline": True},
        {"name": "Sharpe",   "value": f"{sharpe:+.2f}", "inline": True},
    ]
    return {"title": "paper-trade summary", "color": color, "fields": fields,
            "footer": {"text": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())}}
