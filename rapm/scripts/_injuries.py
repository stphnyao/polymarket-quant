"""Pre-game injury fetcher (ESPN summary endpoint).

ESPN's `/summary?event=<gid>` includes per-team `injuries` arrays for
upcoming games. Each entry has athlete + status + body-part details.
This module pulls that, classifies each player as OUT vs UNCERTAIN vs
ACTIVE, and returns a per-team breakdown the predict pipeline can use
to zero injured players from the rapm_lineup_impact calc.

Status taxonomy (collapsed from ESPN's 6+ values):
  OUT       — definitely missing the game (treat as DNP).
              ESPN labels: "Out", "Doubtful"
  UNCERTAIN — probably-playing-but-flagged. We do NOT exclude these
              from the lineup-impact calc (uncertainty cuts both ways
              and our model trained without this signal anyway), but
              we surface them in Discord so the user sees the risk.
              ESPN labels: "Day-To-Day", "Questionable"
  ACTIVE    — anything else / not flagged.
"""

from __future__ import annotations

import requests

ESPN_SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary"
UA = {"User-Agent": "polymarket-more-research/0.1"}

OUT_STATUSES = {"Out", "Doubtful"}
UNCERTAIN_STATUSES = {"Day-To-Day", "Questionable"}


def fetch_pregame_injuries(gid: str, timeout: float = 12.0
                           ) -> dict[str, list[dict]]:
    """Returns {team_abbr: [{pid, name, status, kind, body, side,
    return_date}, ...]} for the upcoming game.

    `kind` collapses ESPN status to one of OUT / UNCERTAIN / (raw status
    string if unrecognized). Empty list if no injuries reported or
    fetch fails (we don't want to block predicts on a flaky API).
    """
    out: dict[str, list[dict]] = {}
    try:
        r = requests.get(ESPN_SUMMARY, params={"event": gid},
                         headers=UA, timeout=timeout)
        r.raise_for_status()
        data = r.json() or {}
    except Exception:
        return out

    for block in (data.get("injuries") or []):
        team = (block.get("team") or {}).get("abbreviation")
        if not team:
            continue
        rows = []
        for inj in (block.get("injuries") or []):
            ath = inj.get("athlete") or {}
            pid = ath.get("id")
            if not pid:
                continue
            status = inj.get("status") or ""
            if status in OUT_STATUSES:
                kind = "OUT"
            elif status in UNCERTAIN_STATUSES:
                kind = "UNCERTAIN"
            else:
                kind = status or "—"
            details = inj.get("details") or {}
            rows.append({
                "pid": str(pid),
                "name": ath.get("displayName") or "",
                "status": status,
                "kind": kind,
                "body": details.get("type") or "",
                "side": details.get("side") or details.get("detail") or "",
                "return_date": (inj.get("returnDate") or "")[:10],
            })
        out[team] = rows
    return out


def out_pids(team_injuries: list[dict]) -> set[str]:
    """Set of pids with kind == OUT (definitely missing the game)."""
    return {r["pid"] for r in team_injuries if r["kind"] == "OUT"}
