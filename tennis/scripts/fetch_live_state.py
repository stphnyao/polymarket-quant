#!/usr/bin/env python3
"""Tennis live match-state data source (in-game truth feed).

The tennis subsystem in this repo is pre-match only: `fetch_historical.py`
pulls Sackmann results, `fetch_polymarket.py` pulls the 60-minute *pre*-match
price window, and `predict_today.py` fires once before the first ball. There
is no live in-game signal for tennis, unlike MLB
(`mlb/scripts/in_game_truth_live.py`, which streams MLBAM linescores during the
slate). This module fills that gap on the DATA side only.

It is a read-only feed, not a trader. It fetches live match state — score,
server, break-point, retirement / walkover / completed — from the Live Tennis
API (https://livetennisapi.com), normalizes it into a frozen `MatchState`, and
emits one JSON object per live match. Wiring those states into a live tennis
strategy (the analogue of the MLB in-game truth-discount scan) is left to a
separate execution module; nothing here places an order or touches a wallet.

Disclosure: this module and the Live Tennis API are maintained by the same
team (the author of this PR). Everything called here — `/matches?status=live`
— is on the free keyed tier (30 req/min, 100 req/day, no card). Free key:
https://livetennisapi.com/subscribe/free. Market prices still come from
Polymarket's Gamma API (see `fetch_polymarket.py`); this feed supplies only
the live match half of an in-game view.

Break-point rule (documented behaviour of the API's score object): a break
point is on when the RECEIVER is at AD, or the receiver is at 40 while the
server is at 0/15/30. It is never on in a tiebreak, and it is treated as
absent whenever the server or the points are null (completed matches carry
null points and empty games arrays). `break_point_side()` returns the receiver
who holds it (1 or 2), or None — three-valued so a caller can tell whose serve
is under threat, not merely that some break point exists.

Usage:
    # one-shot: print current live states as JSON lines
    LIVETENNIS_API_KEY=... python3 tennis/scripts/fetch_live_state.py

    LIVETENNIS_API_KEY=... python3 tennis/scripts/fetch_live_state.py --tour atp
    LIVETENNIS_API_KEY=... python3 tennis/scripts/fetch_live_state.py \
        --watch --interval 30            # poll every 30s (>=2s enforced)

    # offline self-test (no network, no key needed)
    python3 tennis/scripts/fetch_live_state.py --selftest
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

LIVETENNIS_BASE_URL = "https://api.livetennisapi.com/api/public/v1"
# Accept either name; LIVETENNIS_API_KEY matches the reference toolkit.
API_KEY_ENVS = ("LIVETENNIS_API_KEY", "TENNIS_LIVE_API_KEY")
UA = {"User-Agent": "polymarket-more-research/0.1 (tennis-live-state)"}
TIMEOUT = 15
MIN_INTERVAL_SEC = 2.0  # respect the free-tier 30 req/min ceiling

# event_status markers. The API reports a terminal reason string on completed
# matches (null while in progress). We match case-insensitively on substrings
# so "Retired", "Retirement", "Walkover", "W/O" all classify.
_RETIRE_MARKERS = ("retir",)
_WALKOVER_MARKERS = ("walkover", "w/o", "w.o")


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _load_env_file(path: Path, *, override: bool = False) -> None:
    """Minimal .env loader (mirrors mlb/scripts/in_game_truth_live.py)."""
    if not path.exists():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if not key:
            continue
        if override or key not in os.environ:
            os.environ[key] = value


def _api_key() -> str:
    for env in API_KEY_ENVS:
        val = os.environ.get(env)
        if val:
            return val.strip()
    return ""


def _safe_int(raw: Any) -> int | None:
    try:
        if raw in (None, ""):
            return None
        return int(raw)
    except (TypeError, ValueError):
        return None


# ----------------------------------------------------------------------------
# Pure score logic (no network; unit-tested offline)
# ----------------------------------------------------------------------------

def break_point_side(score: dict[str, Any] | None) -> int | None:
    """Return the receiver (1 or 2) facing a break point, else None.

    Conservative on nulls and tiebreaks (returns None). Three-valued: 1, 2,
    or None, where None conflates "no break point" and "undetermined", matching
    the API's own null-safe contract.
    """
    if not score or score.get("is_tiebreak"):
        return None
    server = score.get("server")
    if server not in (1, 2):
        return None
    points = score.get("points") or []
    if len(points) != 2 or points[0] is None or points[1] is None:
        return None
    receiver = 2 if server == 1 else 1
    receiver_pts = str(points[receiver - 1])
    server_pts = str(points[server - 1])
    if receiver_pts == "AD":
        return receiver
    if receiver_pts == "40" and server_pts in ("0", "15", "30"):
        return receiver
    return None


def is_break_point(score: dict[str, Any] | None) -> bool:
    """Bool convenience over break_point_side()."""
    return break_point_side(score) is not None


def current_games(score: dict[str, Any] | None) -> tuple[int, int] | None:
    """(p1, p2) games in the set in progress, or None.

    The API's `score.games` is [p1_games_per_set, p2_games_per_set]; the set in
    progress is the last entry of each list.
    """
    if not score:
        return None
    games = score.get("games") or []
    if len(games) != 2:
        return None
    p1, p2 = games[0] or [], games[1] or []
    if not p1 or not p2:
        return None
    a, b = _safe_int(p1[-1]), _safe_int(p2[-1])
    if a is None or b is None:
        return None
    return (a, b)


def score_line(score: dict[str, Any] | None) -> str:
    """Render "6-4 3-2 (40-15)" from a score object."""
    if not score:
        return ""
    games = score.get("games") or []
    parts: list[str] = []
    if len(games) == 2 and games[0] and len(games[0]) == len(games[1]):
        parts = [f"{a}-{b}" for a, b in zip(games[0], games[1])]
    points = score.get("points") or []
    if len(points) == 2 and points[0] is not None and points[1] is not None:
        parts.append(f"({points[0]}-{points[1]})")
    return " ".join(parts)


def _classify_event_status(event_status: str | None) -> tuple[bool, bool]:
    """(retired, walkover) from the API's event_status string."""
    if not event_status:
        return (False, False)
    low = str(event_status).lower()
    retired = any(m in low for m in _RETIRE_MARKERS)
    walkover = any(m in low for m in _WALKOVER_MARKERS)
    return (retired, walkover)


# ----------------------------------------------------------------------------
# Normalized state
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class MatchState:
    match_id: int | None
    tour: str | None
    tournament: str | None
    surface: str | None
    status: str | None          # live / completed / upcoming
    event_status: str | None    # terminal reason string, null while live
    is_doubles: bool
    p1_name: str | None
    p2_name: str | None
    sets: tuple[int, ...]        # (p1_sets, p2_sets)
    games: tuple[int, int] | None  # current-set (p1, p2)
    points: tuple[str | None, str | None] | None
    server: int | None
    is_tiebreak: bool
    break_point_side: int | None  # receiver facing break point (1/2) or None
    completed: bool
    retired: bool
    walkover: bool
    winner: int | None
    withdrew: int | None
    score_line: str
    live_as_of: str | None       # score.timestamp (ISO), advisory

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_match(raw: dict[str, Any]) -> MatchState | None:
    """Normalize one raw /matches row into a MatchState. None if not a dict."""
    if not isinstance(raw, dict):
        return None
    players = raw.get("players") or {}
    p1 = players.get("p1") or {}
    p2 = players.get("p2") or {}
    score = raw.get("score") or {}

    raw_sets = score.get("sets") or []
    sets = tuple(v for v in (_safe_int(x) for x in raw_sets) if v is not None)

    raw_points = score.get("points")
    points: tuple[str | None, str | None] | None = None
    if isinstance(raw_points, list) and len(raw_points) == 2:
        points = (
            None if raw_points[0] is None else str(raw_points[0]),
            None if raw_points[1] is None else str(raw_points[1]),
        )

    status = raw.get("status")
    event_status = raw.get("event_status")
    retired, walkover = _classify_event_status(event_status)

    return MatchState(
        match_id=_safe_int(raw.get("id")),
        tour=raw.get("tour"),
        tournament=raw.get("tournament"),
        surface=raw.get("surface"),
        status=status,
        event_status=event_status,
        is_doubles=bool(raw.get("is_doubles")),
        p1_name=p1.get("name"),
        p2_name=p2.get("name"),
        sets=sets,
        games=current_games(score),
        points=points,
        server=_safe_int(score.get("server")),
        is_tiebreak=bool(score.get("is_tiebreak")),
        break_point_side=break_point_side(score),
        completed=(status == "completed"),
        retired=retired,
        walkover=walkover,
        winner=_safe_int(raw.get("winner")),
        withdrew=_safe_int(raw.get("withdrew")),
        score_line=score_line(score),
        live_as_of=score.get("timestamp"),
    )


# ----------------------------------------------------------------------------
# Feed
# ----------------------------------------------------------------------------

def fetch_live_raw(
    tour: str | None = None,
    *,
    api_key: str | None = None,
    base_url: str = LIVETENNIS_BASE_URL,
    limit: int = 50,
    session: requests.Session | None = None,
) -> list[dict[str, Any]]:
    """GET /matches?status=live. Returns the raw `data` list ([] on error)."""
    key = api_key or _api_key()
    if not key:
        raise RuntimeError(
            "No Live Tennis API key. Set LIVETENNIS_API_KEY (free key: "
            "https://livetennisapi.com/subscribe/free)."
        )
    params: dict[str, Any] = {"status": "live", "limit": limit}
    if tour:
        params["tour"] = tour
    sess = session or requests.Session()
    try:
        r = sess.get(
            base_url.rstrip("/") + "/matches",
            params=params,
            headers={**UA, "X-API-Key": key},
            timeout=TIMEOUT,
        )
    except requests.RequestException as exc:
        print(f"[tennis-live] request failed: {exc}", file=sys.stderr)
        return []
    if r.status_code == 429:
        print("[tennis-live] rate limited (free tier 30/min, 100/day); "
              "slow the polling cadence", file=sys.stderr)
        return []
    if not r.ok:
        print(f"[tennis-live] HTTP {r.status_code}: {r.text[:200]}",
              file=sys.stderr)
        return []
    try:
        body = r.json()
    except ValueError:
        return []
    data = body.get("data") if isinstance(body, dict) else None
    return data if isinstance(data, list) else []


def fetch_live_states(
    tour: str | None = None,
    *,
    api_key: str | None = None,
    session: requests.Session | None = None,
) -> list[MatchState]:
    """Fetch and normalize the current live matches."""
    out: list[MatchState] = []
    for raw in fetch_live_raw(tour, api_key=api_key, session=session):
        st = parse_match(raw)
        if st is not None:
            out.append(st)
    return out


# ----------------------------------------------------------------------------
# Offline self-test (runnable without a key or network)
# ----------------------------------------------------------------------------

def _selftest() -> int:
    # Server p1 at 15, receiver p2 at 40 -> break point for receiver (2).
    s = {"points": ["15", "40"], "server": 1, "is_tiebreak": False}
    assert break_point_side(s) == 2, break_point_side(s)
    assert is_break_point(s) is True

    # Server p1 at 40, receiver p2 at AD -> break point for receiver (2).
    s = {"points": ["40", "AD"], "server": 1, "is_tiebreak": False}
    assert break_point_side(s) == 2

    # Server p2 (server==2), receiver p1 at 40 vs server 30 -> break for 1.
    s = {"points": ["40", "30"], "server": 2, "is_tiebreak": False}
    assert break_point_side(s) == 1

    # Deuce (40-40): not a break point.
    s = {"points": ["40", "40"], "server": 1, "is_tiebreak": False}
    assert break_point_side(s) is None

    # Server holds AD (server==1 at AD): not a break point against server.
    s = {"points": ["AD", "40"], "server": 1, "is_tiebreak": False}
    assert break_point_side(s) is None

    # Tiebreak: never a break point, even at 6-6-ish points.
    s = {"points": ["6", "6"], "server": 1, "is_tiebreak": True}
    assert break_point_side(s) is None

    # Null server / null points: conservative None.
    assert break_point_side({"points": [None, None], "server": None}) is None
    assert break_point_side(None) is None

    # current_games picks the set in progress.
    assert current_games({"games": [[6, 3, 2], [4, 6, 2]]}) == (2, 2)
    assert current_games({"games": []}) is None

    # score_line rendering.
    line = score_line({"games": [[6, 3], [4, 2]], "points": ["40", "15"]})
    assert line == "6-4 3-2 (40-15)", line

    # event_status classification.
    assert _classify_event_status("Retired") == (True, False)
    assert _classify_event_status("Walkover") == (False, True)
    assert _classify_event_status(None) == (False, False)

    # parse_match on a live singles row (matches the API fixture shape).
    live_row = {
        "id": 90214, "tour": "atp", "tournament": "Cincinnati Open",
        "surface": "hard", "status": "live", "event_status": None,
        "is_doubles": False,
        "players": {"p1": {"name": "Sebastian Baez"},
                    "p2": {"name": "Francisco Cerundolo"}},
        "score": {"sets": [1, 1], "games": [[6, 3, 2], [4, 6, 2]],
                  "points": ["40", "AD"], "server": 1, "is_tiebreak": False,
                  "timestamp": "2026-08-18T02:31:20Z"},
        "winner": None, "withdrew": None,
    }
    st = parse_match(live_row)
    assert st is not None
    assert st.match_id == 90214
    assert st.sets == (1, 1)
    assert st.games == (2, 2)
    assert st.points == ("40", "AD")
    assert st.server == 1
    assert st.break_point_side == 2   # p1 serving, p2 at AD -> p2 can break
    assert st.completed is False and st.retired is False
    assert st.score_line == "6-4 3-6 2-2 (40-AD)", st.score_line

    # parse_match on a completed-by-retirement row (null points, empty games).
    ret_row = {
        "id": 90209, "tour": "atp", "status": "completed",
        "event_status": "Retired", "is_doubles": False,
        "players": {"p1": {"name": "Tommy Paul"},
                    "p2": {"name": "Adolfo Vallejo"}},
        "score": {"sets": [1, 0], "games": [], "points": [None, None],
                  "server": None, "is_tiebreak": False, "timestamp": None},
        "winner": 1, "withdrew": 2,
    }
    st = parse_match(ret_row)
    assert st is not None
    assert st.completed is True
    assert st.retired is True and st.walkover is False
    assert st.winner == 1 and st.withdrew == 2
    assert st.break_point_side is None
    assert st.games is None

    print("selftest OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tour", choices=["atp", "wta", "challenger"], default=None,
                    help="Filter to one tour (default: all live matches)")
    ap.add_argument("--watch", action="store_true",
                    help="Poll continuously instead of a single fetch")
    ap.add_argument("--interval", type=float, default=30.0,
                    help="Seconds between polls in --watch (min 2s)")
    ap.add_argument("--break-points-only", action="store_true",
                    help="Emit only matches currently at a break point")
    ap.add_argument("--selftest", action="store_true",
                    help="Run offline unit checks (no key/network) and exit")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()

    _load_env_file(ROOT / ".env")

    def emit_once(sess: requests.Session) -> None:
        states = fetch_live_states(args.tour, session=sess)
        for st in states:
            if args.break_points_only and st.break_point_side is None:
                continue
            print(json.dumps(st.to_dict(), default=str))

    sess = requests.Session()
    if not args.watch:
        emit_once(sess)
        return 0

    interval = max(args.interval, MIN_INTERVAL_SEC)
    try:
        while True:
            emit_once(sess)
            sys.stdout.flush()
            time.sleep(interval)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
