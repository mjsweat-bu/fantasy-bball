"""Tests for analysis/similar_health.py (do Similar players' lookalikes stay alike?): offline."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "analysis"), str(ROOT / "src")]

import similar_health as sh  # noqa: E402

START = pd.Timestamp("2026-10-20")
BASE = np.array([14, 5, 3, 0.9, 0.6, 1.6, 1.6, 5, 11, 2.4, 3])
COLS = ["pts", "reb", "ast", "stl", "blk", "tov", "fg3m", "fgm", "fga", "ftm", "fta"]
# two kinds of player: guards (points, assists, threes) and bigs (rebounds, blocks, FG%)
GUARD = np.array([4, -2, 3, 0.4, -0.4, 0.8, 1.2, 0.5, 2.5, 1, 1])
BIG = np.array([-1, 4, -1.5, -0.2, 1, -0.2, -1.2, 1, 0.5, -0.5, 0.3])


def season(days=80, n=120, swap_after=None):
    """n players, every other day: half guards, half bigs, better players stronger versions of the same shape.
    swap_after: from that day on every player's shape is his own at random (lookalikes no longer hold)."""
    rng, rows = np.random.default_rng(0), []
    own = rng.normal(0, 1, (n, len(COLS))) * np.abs(GUARD)
    for i in range(n):
        shape, level = (GUARD if i % 2 else BIG), 1.4 - i / n
        for d in range(0, days, 2):
            day = START + pd.Timedelta(days=d)
            s = own[i] if swap_after is not None and day >= swap_after else shape * level
            rows.append([i + 1, day, 30.0, *np.maximum(BASE + s + rng.normal(0, 0.15, len(COLS)), 0.05)])
    return pd.DataFrame(rows, columns=["espn_player_id", "game_date", "minutes", *COLS])


POS = {i: "PG" for i in range(1, 121)}       # one position for all, so it says nothing about shape


def test_lookalikes_beat_the_same_position_when_shapes_last():
    h = sh.health(season(), None, POS, "2027-01-08")
    assert h["windows"] and all(w["alike"] > w["position"] + 0.3 for w in h["windows"]) and not h["flag"]
    assert all(w["source"] == "box scores" for w in h["windows"])
    d = pd.to_datetime([w["date"] for w in h["windows"]])
    assert (d.weekday == 0).all() and d[0] == pd.Timestamp("2026-11-16")          # first Monday 21+ days in
    assert pd.Timestamp(h["next"]) == d[-1] + pd.Timedelta(days=7 + sh.HORIZON + 1)


def test_next_check_stops_at_the_season_end():
    box, last = season(), pd.Timestamp("2027-01-07")
    due = pd.Timestamp(sh.health(box, None, POS, "2027-01-08")["next"]) - pd.Timedelta(days=2)     # its last game day
    assert sh.health(box, None, POS, last, due)["next"] and sh.health(box, None, POS, last, due - pd.Timedelta(days=1))["next"] is None


def test_flag_when_lookalikes_stop_matching():
    h = sh.health(season(swap_after=pd.Timestamp("2026-11-16")), None, POS, "2026-12-22")   # later weeks learn the new shapes
    assert len(h["windows"]) == 2 and h["windows"][-1]["alike"] < sh.FLAG_BELOW and h["flag"]


def test_windows_wait_until_their_games_are_over():
    box = season()
    assert sh.health(box, None, POS, "2026-12-14")["windows"] == []               # 28 days after 11-16: not yet
    assert len(sh.health(box, None, POS, "2026-12-15")["windows"]) == 1
    assert sh.health(box[box.game_date < "2026-12-10"], None, POS, "2026-12-15")["windows"] == []     # games missing


def test_picks_never_read_games_from_the_day_on():
    box, D = season(), pd.Timestamp("2026-11-16")
    known, source = sh.known_before(D, box, None)
    assert source == "box scores" and known.game_date.max() < D
    proj = box[box.game_date >= D - pd.Timedelta(days=10)]
    assert sh.known_before(D, box, proj)[1] == "box scores"                       # 3-4 game days: not a full week
    daily = pd.concat([proj.assign(game_date=D + pd.Timedelta(days=k)) for k in range(-9, 5)])
    known, source = sh.known_before(D, box, daily)
    assert source == "projections" and known.game_date.min() == D - pd.Timedelta(days=7) and known.game_date.max() < D


def test_split_test_finds_lasting_shapes():
    r = sh.split_test(season(days=100, n=220), 2027)
    assert r["players"] >= 200 and r["same_player_top5"] >= r["same_player_first"] > 5 * r["same_player_guess"]
    assert r["second_half_alike"] > r["second_half_any_cheaper"] + 0.3


def test_payload_reports_a_missing_database():
    pytest.importorskip("fbb.ml.breakout")

    def boom(sql):
        raise RuntimeError("down")
    p = sh.payload(2027, read=boom)
    assert p["windows"] == [] and not p["flag"] and "RuntimeError" in p["note"]
