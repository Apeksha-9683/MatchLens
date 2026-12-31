import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import extras


def st(t, r, w, b=(), balls=None):
    return {"time": t, "runs": r, "wickets": w, "batters": b, "balls": balls}


def test_parse():
    p = extras.parse_scoreboard("IND 186/4 (18.2) Kohli 49 (30)")
    assert (p["runs"], p["wickets"], p["balls"], p["batters"]) == (186, 4, 110, (49,))


def test_score_events():
    s = [st(0, 180, 3, (45,)), st(10, 186, 3, (51,)), st(20, 186, 4), st(30, 0, 0)]
    assert [e["event"] for e in extras.score_events(s)] == ["Six", "Fifty", "Wicket"]


def test_unsupported_event_flagged():
    ev = [{"time": 5, "event": "Six", "confidence": 0.9, "source": "commentary"}]
    out = extras.merge_scoreboard(ev, [], [st(0, 1, 0), st(30, 1, 0)])
    assert out[0]["source"] == "not on scoreboard"


def test_clip_ranges_merge():
    assert extras.clip_ranges([{"time": 10}, {"time": 14}], 60) == [[4, 19]]
