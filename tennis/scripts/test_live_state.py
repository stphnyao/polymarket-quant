#!/usr/bin/env python3
"""Offline unit tests for tennis/scripts/fetch_live_state.py.

Pure-function coverage only — no network, no API key. Collectable by pytest
(`pytest tennis/scripts/test_live_state.py`) and also runnable directly
(`python3 tennis/scripts/test_live_state.py`), matching the runnable-script
convention of the other test_*.py files in this tree.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_live_state as fls  # noqa: E402


# -- break_point_side --------------------------------------------------------

def test_break_point_receiver_at_40_vs_server_15():
    s = {"points": ["15", "40"], "server": 1, "is_tiebreak": False}
    assert fls.break_point_side(s) == 2
    assert fls.is_break_point(s) is True


def test_break_point_receiver_at_AD():
    s = {"points": ["40", "AD"], "server": 1, "is_tiebreak": False}
    assert fls.break_point_side(s) == 2


def test_break_point_server_two_receiver_one():
    s = {"points": ["40", "30"], "server": 2, "is_tiebreak": False}
    assert fls.break_point_side(s) == 1


def test_deuce_is_not_break_point():
    s = {"points": ["40", "40"], "server": 1, "is_tiebreak": False}
    assert fls.break_point_side(s) is None
    assert fls.is_break_point(s) is False


def test_server_advantage_is_not_break_point():
    s = {"points": ["AD", "40"], "server": 1, "is_tiebreak": False}
    assert fls.break_point_side(s) is None


def test_tiebreak_never_break_point():
    s = {"points": ["6", "6"], "server": 1, "is_tiebreak": True}
    assert fls.break_point_side(s) is None


def test_break_point_conservative_on_nulls():
    assert fls.break_point_side({"points": [None, None], "server": None}) is None
    assert fls.break_point_side({"points": ["40"], "server": 1}) is None
    assert fls.break_point_side(None) is None


# -- current_games / score_line ---------------------------------------------

def test_current_games_picks_set_in_progress():
    assert fls.current_games({"games": [[6, 3, 2], [4, 6, 2]]}) == (2, 2)


def test_current_games_none_when_missing():
    assert fls.current_games({"games": []}) is None
    assert fls.current_games({}) is None
    assert fls.current_games(None) is None


def test_score_line_render():
    line = fls.score_line({"games": [[6, 3], [4, 2]], "points": ["40", "15"]})
    assert line == "6-4 3-2 (40-15)"


# -- event_status classification --------------------------------------------

def test_classify_retired():
    assert fls._classify_event_status("Retired") == (True, False)
    assert fls._classify_event_status("Retirement") == (True, False)


def test_classify_walkover():
    assert fls._classify_event_status("Walkover") == (False, True)
    assert fls._classify_event_status("W/O") == (False, True)


def test_classify_none():
    assert fls._classify_event_status(None) == (False, False)
    assert fls._classify_event_status("") == (False, False)


# -- parse_match -------------------------------------------------------------

def test_parse_live_singles_row():
    row = {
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
    st = fls.parse_match(row)
    assert st is not None
    assert st.match_id == 90214
    assert st.tour == "atp"
    assert st.sets == (1, 1)
    assert st.games == (2, 2)
    assert st.points == ("40", "AD")
    assert st.server == 1
    assert st.break_point_side == 2
    assert st.completed is False
    assert st.retired is False
    assert st.score_line == "6-4 3-6 2-2 (40-AD)"


def test_parse_completed_retirement_row():
    row = {
        "id": 90209, "tour": "atp", "status": "completed",
        "event_status": "Retired", "is_doubles": False,
        "players": {"p1": {"name": "Tommy Paul"},
                    "p2": {"name": "Adolfo Vallejo"}},
        "score": {"sets": [1, 0], "games": [], "points": [None, None],
                  "server": None, "is_tiebreak": False, "timestamp": None},
        "winner": 1, "withdrew": 2,
    }
    st = fls.parse_match(row)
    assert st is not None
    assert st.completed is True
    assert st.retired is True
    assert st.walkover is False
    assert st.winner == 1
    assert st.withdrew == 2
    assert st.break_point_side is None
    assert st.games is None


def test_parse_non_dict_returns_none():
    assert fls.parse_match(None) is None
    assert fls.parse_match([]) is None


def test_to_dict_is_json_serializable():
    import json
    row = {"id": 1, "tour": "wta", "status": "live",
           "players": {"p1": {"name": "A"}, "p2": {"name": "B"}},
           "score": {"sets": [0, 0], "games": [[1], [2]],
                     "points": ["0", "0"], "server": 2, "is_tiebreak": False}}
    st = fls.parse_match(row)
    assert st is not None
    json.dumps(st.to_dict(), default=str)  # must not raise


def _run_all() -> int:
    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
    print(f"ok - {len(fns)} tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(_run_all())
