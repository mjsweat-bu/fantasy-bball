"""analysis/dynasty.py: who is a franchise player, what a drop costs later, and the long-term side of Breakouts (offline)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import dynasty as dy  # noqa: E402


def test_a_franchise_player_is_one_by_value_or_because_nearly_every_league_rosters_him():
    v = dy.Values(rank={1: dy.FRANCHISE_RANK, 2: dy.FRANCHISE_RANK + 1, 3: 150}, owned={2: dy.FRANCHISE_OWNED - 0.1, 3: 99.0})
    assert [v.franchise(i) for i in (1, 2, 3, 4)] == [True, False, True, False]        # 4: nothing known about him
    assert v.franchise(2, owned=dy.FRANCHISE_OWNED) and not v.franchise(3, owned=10)         # a fresher percentage wins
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
    f = dy.future_values([15, 16, 11, 19], [25, 26], {15: 5, 16: 6, 11: 1, 25: 5, 26: 6}, future, young)
    assert f == {15: dy.PROSPECT_VALUE, 16: 6.0, 11: 1.0, 19: dy.PROSPECT_VALUE, 25: 0.5, 26: dy.FREE_AGENT_CAP}
    assert dy.price(f, 15, 25) > 0
    # a free agent counts for less than any trade piece, however good his numbers look
    assert dy.FREE_AGENT_CAP < dy.TRADE_PIECE and dy.price(f, 16, 26) > 0


def test_the_price_rises_as_the_season_runs_out():
    assert dy.rate() == dy.rate(20) == dy.rate(dy.HORIZON) == pytest.approx(dy.DYNASTY_COST / dy.HORIZON)      # no pickup counts for longer
    assert dy.rate(5) == pytest.approx(2 * dy.rate(10)) and dy.rate(1) == dy.rate(0.5) == dy.DYNASTY_COST
    f = {1: 2.0, 2: 0.5}
    assert dy.price(f, 1, 2, dy.rate(1)) == pytest.approx(1.5 * dy.DYNASTY_COST) and dy.price(f, 2, 1, dy.rate(1)) == 0
    assert dy.Values(left=4).rate == dy.rate(4) and dy.Values().rate == dy.rate()
    league = {"settings": {"scheduleSettings": {"matchupPeriods": {str(k): [k] for k in range(1, 21)}}}, "status": {"currentMatchupPeriod": 11}}
    assert dy.matchups_left(league) == 10
    league["status"]["currentMatchupPeriod"] = 21           # the season is over
    assert dy.matchups_left(league) == 1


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
    assert v.future == {15: dy.PROSPECT_VALUE, 11: 5.0, 12: dy.FREE_AGENT_CAP, 13: 1.0, 14: dy.FREE_AGENT_CAP}
    assert v.owned == {15: 3.0, 11: 99.0, 13: 1.0, 14: 0.0}
    out = dy.outlook(v, [13, 99])
    assert out["players"] == {"13": {"age": 27, "rank": 4}, "99": {"age": None, "rank": None}}
    assert [p["player_name"] for p in out["stash"]] == ["Free", "Free too"]           # free agents with an NBA team only


def test_trade_pieces_are_worth_keeping_but_not_franchise_players():
    v = dy.Values(rank={1: 5, 2: 110, 3: 155, 4: 180}, owned={5: 90.0}, future={1: 9.0, 2: 4.3, 3: dy.TRADE_PIECE, 4: 1.2, 5: 3.0})
    assert [v.piece(i) for i in (1, 2, 3, 4, 5, 6)] == [False, True, True, False, False, False]
    assert v.piece(5, owned=20)                         # his ownership fell


def test_without_a_database_the_tools_go_on():
    v, note = dy.try_load(2027, load=lambda season, m: 1 / 0)
    assert v.rank == {} and "ZeroDivisionError" in note and v.franchise(1, owned=95)
    assert dy.try_load(2027, "m", load=lambda season, m: (season, m)) == ((2027, "m"), None)
