"""analysis/dynasty.py: who is a staple, what a drop costs later, and the long-term side of Breakouts (offline)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import dynasty as dy  # noqa: E402


def test_a_staple_is_one_by_value_or_because_nearly_every_league_rosters_him():
    v = dy.Values(rank={1: dy.STAPLE_RANK, 2: dy.STAPLE_RANK + 1, 3: 150}, owned={2: dy.STAPLE_OWNED - 0.1, 3: 99.0})
    assert [v.staple(i) for i in (1, 2, 3, 4)] == [True, False, True, False]        # 4: nothing known about him
    assert v.staple(2, owned=dy.STAPLE_OWNED) and not v.staple(3, owned=10)         # a fresher percentage wins
    assert v.by_name([(1, "A"), (2, "B")]) == {"A": float("inf"), "B": 0.0}


def test_long_term_value_and_the_prospect_minimum():
    ages = {1: 25, 2: 30, 4: 28, 5: 20, 6: 21}
    five = {1: [1.0, 1.0], 2: [4.0, 1.0], 4: [0.0, 0.0], 5: [0.0, 0.5], 6: [1.0, 6.0]}
    m = SimpleNamespace(A=pd.DataFrame([dict(PLAYER_ID=7, AGE=33, season=2027), dict(PLAYER_ID=8, AGE=22, season=2025)]), season=2027,
                        talent=lambda p: (1, ages[p]) if p in ages else (None, None),
                        dynasty=lambda p, *a: [{"VAR9": x} for x in five[p]])
    ranks, future, young, ages = dy.long_term(m, [1, 2, 3, 4, 5, 6, 7, 8])
    assert ages[1] == 25 and ages[7] == 33 and ages[8] == 24 and ages[3] is None
    assert ranks == {6: 1, 2: 2, 1: 3, 5: 4}                # no value: no rank
    assert future[1] == future[2] == 1.0 and future[4] == 0  # this season doesn't count as future
    assert young == {3, 5, 6}                               # nothing known about 3; 7 is 33, 8 was 22 two years ago
    # on a roster a prospect has a minimum; as a free agent he doesn't, so he can't pay for dropping one
    f = dy.future_values([15, 16, 11, 19], [25], {15: 5, 16: 6, 11: 1, 25: 5}, future, young)
    assert f == {15: dy.PROSPECT_VALUE, 16: 6.0, 11: 1.0, 19: dy.PROSPECT_VALUE, 25: 0.5}
    assert dy.price(f, 15, 25) > 0


def rows():
    r = dict(nba_team="BOS", positions="PG", injury_status="ACTIVE")
    return pd.DataFrame([
        dict(espn_player_id=15, nba_player_id=5, player_name="Rookie", fantasy_team_id=4, pct_owned=3.0, **r),
        dict(espn_player_id=11, nba_player_id=1, player_name="Star", fantasy_team_id=7, pct_owned=99.0, **r),
        dict(espn_player_id=12, nba_player_id=2, player_name="Free", fantasy_team_id=None, pct_owned=None, **r),
        dict(espn_player_id=13, nba_player_id=3, player_name="Free too", fantasy_team_id=None, pct_owned=1.0, **r),
        dict(espn_player_id=14, nba_player_id=4, player_name="Left the NBA", fantasy_team_id=None, pct_owned=0.0, **{**r, "nba_team": None})])


def model():
    five = {1: [5.0, 5.0], 2: [1.0, 2.0], 3: [1.0, 1.0], 4: [4.0, 4.0], 5: [0.0, 0.0]}
    return SimpleNamespace(season=2027, talent=lambda p: (1, 20 if p == 5 else 27), dynasty=lambda p, *a: [{"VAR9": x} for x in five[p]])


def test_values_and_the_breakouts_side():
    v = dy.values(model(), rows())
    assert v.rank == {11: 1, 14: 2, 12: 3, 13: 4} and v.young == {15}
    assert v.future == {15: dy.PROSPECT_VALUE, 11: 5.0, 12: 2.0, 13: 1.0, 14: 4.0}
    assert v.owned == {15: 3.0, 11: 99.0, 13: 1.0, 14: 0.0}
    out = dy.outlook(v, [13, 99])
    assert out["players"] == {"13": {"age": 27, "rank": 4, "future": 1.0}, "99": {"age": None, "rank": None, "future": 0.0}}
    assert [p["player_name"] for p in out["stash"]] == ["Free", "Free too"]           # free agents with an NBA team only


def test_without_a_database_the_tools_go_on():
    v, note = dy.try_load(2027, load=lambda season, m: 1 / 0)
    assert v.rank == {} and "ZeroDivisionError" in note and v.staple(1, owned=95)
    assert dy.try_load(2027, "m", load=lambda season, m: (season, m)) == ((2027, "m"), None)
