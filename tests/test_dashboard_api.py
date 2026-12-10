"""dashboard/api/app.py helpers (offline). Skipped where FastAPI isn't installed (slim cloud install)."""
import importlib.util
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dashboard_app", ROOT / "dashboard" / "api" / "app.py")
app = importlib.util.module_from_spec(spec)
sys.modules["dashboard_app"] = app
spec.loader.exec_module(app)


def test_clean_makes_json_safe_values():
    out = app.clean({"a": np.float64(1.5), "b": float("nan"), "c": np.array([1, 2]), "d": np.bool_(True),
                     "e": date(2026, 12, 16), "f": (np.int64(3), math.inf), 7: {"g": None}})
    assert out == {"a": 1.5, "b": None, "c": [1, 2], "d": True, "e": "2026-12-16", "f": [3, None], "7": {"g": None}}


def test_parse_avail():
    assert app.parse_avail(["Darius Garland=0.5", "A=B Name=2"]) == {"Darius Garland": 0.5, "A=B Name": 1.0}
    assert app.parse_avail(None) == {}
    with pytest.raises(app.HTTPException):
        app.parse_avail(["no number"])


def test_cached_runs_once_per_key():
    calls = []
    app._cache.clear()
    assert app.cached(("t", 1), lambda: calls.append(1) or "x") == "x"
    assert app.cached(("t", 1), lambda: calls.append(1) or "y") == "x"
    assert len(calls) == 1
    app._cache.clear()


def test_check_team_accepts_league_teams_only():
    teams = [{"team_id": 1}, {"team_id": 4}]
    assert app.check_team(4, teams) == 4
    with pytest.raises(app.HTTPException) as e:
        app.check_team(99, teams)
    assert e.value.status_code == 404


def test_static_export_caches_identical_espn_requests():
    spec2 = importlib.util.spec_from_file_location("export_static", ROOT / "dashboard" / "export_static.py")
    ex = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(ex)
    calls = []

    class Fake:
        def league_get(self, params=None):
            calls.append(params)
            return {"n": len(calls)}
        season = 2027

    c = ex.CachedRequests(Fake())
    a = c.league_get(params={"view": ["mTeam"], "scoringPeriodId": 52})
    b = c.league_get(params={"scoringPeriodId": 52, "view": ["mTeam"]})     # same request, keys reordered
    d = c.league_get(params={"view": ["mTeam"], "scoringPeriodId": 53})
    assert a is b and a != d and len(calls) == 2
    assert c.season == 2027                                                 # other attributes pass through


def test_player_map_sql_has_params_and_windows():
    sql = (ROOT / "sql" / "analysis" / "dashboard_player_map.sql").read_text()
    assert "params AS (\n    SELECT 2027 AS season\n)" in sql            # read_query can swap the season in
    assert "season_type = 'Regular Season'" in sql
    for win in ("career", "season", "last15", "last5", "last3"):
        assert f"'{win}'" in sql
    assert [k for k, _ in app.MAP_WINDOWS] == ["career", "season", "last15", "last5", "last3"]


def test_player_map_payload_nests_windows_per_player():
    import pandas as pd
    stats = dict(min=30.0, pts=20.123, reb=5.0, ast=4.0, fg3m=2.0, stl=1.0, blk=0.5, tov=2.0,
                 fg_pct=0.512345, ft_pct=float("nan"))
    df = pd.DataFrame([
        dict(nba_player_id=1, espn_player_id=11.0, player_name="A", nba_team="BOS", positions="PG,SG",
             fantasy_team_id=4.0, roster_as_of=pd.Timestamp("2026-12-10T03:00Z"), win="career", gp=100, **stats),
        dict(nba_player_id=1, espn_player_id=11.0, player_name="A", nba_team="BOS", positions="PG,SG",
             fantasy_team_id=4.0, roster_as_of=pd.Timestamp("2026-12-10T03:00Z"), win="last3", gp=3, **stats),
        dict(nba_player_id=2, espn_player_id=float("nan"), player_name="B", nba_team="PHI", positions="",
             fantasy_team_id=float("nan"), roster_as_of=pd.Timestamp("2026-12-10T03:00Z"), win="season", gp=7, **stats),
    ])
    out = app.player_map_payload(df, season=2027)
    assert out["season"] == 2027 and out["roster_as_of"].startswith("2026-12-10T03:00")
    assert [w["label"] for w in out["windows"]][0] == "Since 2021-22"
    a, b = out["players"]
    assert a["positions"] == ["PG", "SG"] and a["fantasy_team_id"] == 4 and a["espn_player_id"] == 11
    assert set(a["stats"]) == {"career", "last3"} and a["stats"]["career"]["gp"] == 100
    assert a["stats"]["last3"]["pts"] == 20.12 and a["stats"]["last3"]["fg_pct"] == 0.5123
    assert a["stats"]["last3"]["ft_pct"] is None                        # no free throws: no FT%
    assert b["positions"] == [] and b["fantasy_team_id"] is None and b["espn_player_id"] is None   # free agent


def test_trade_players_sql_has_params():
    sql = (ROOT / "sql" / "analysis" / "dashboard_trade_players.sql").read_text()
    assert "params AS (\n    SELECT 2027 AS season\n)" in sql
    assert "'ratings' -> '0' ->> 'totalRating'" in sql and "season_type = 'Regular Season'" in sql


def test_trade_names_and_sim_request_validation():
    import pandas as pd
    rosters = pd.DataFrame({"team_id": [4, 4, 1], "player_id": [11, 12, 21], "player_name": ["A", "B", "C"]})
    assert app.trade_names(rosters, [12, 11], 4, "give") == ["B", "A"]
    with pytest.raises(app.HTTPException) as e:
        app.trade_names(rosters, [21], 4, "give")                       # on team 1, not 4
    assert e.value.status_code == 400
    req = app.TradeSim(partner=1, give=[11], get=[21])
    assert req.team == app.TEAM_ID and req.sims == 300 and req.modes == ["talent"] and req.drop == []
    assert req.cats == ["PTS", "REB", "AST", "3PM", "STL", "BLK", "TO", "FG%", "FT%"]
    with pytest.raises(Exception):
        app.TradeSim(partner=1, give=[], get=[21])                      # each side needs a player
    with pytest.raises(Exception):
        app.TradeSim(partner=1, give=[11], get=[21], sims=10_000)


def test_check_trade_ids():
    players = [{"espn_player_id": i, "fantasy_team_id": 4} for i in range(1, 19)] + \
              [{"espn_player_id": 100 + i, "fantasy_team_id": 7} for i in range(16)]
    ok = app.TradeSim(team=4, partner=7, give=[1], get=[100, 101], drop=[2])
    app.check_trade_ids(players, ok, 18)
    for bad in (app.TradeSim(team=4, partner=7, give=[100], get=[101]),                 # give from their roster
                app.TradeSim(team=4, partner=7, give=[1], get=[2]),                     # get from mine
                app.TradeSim(team=4, partner=7, give=[1], get=[100], drop=[2]),         # 1-for-1 needs no drop
                app.TradeSim(team=4, partner=7, give=[1], get=[100, 101], drop=[1])):   # give and drop the same
        with pytest.raises(app.HTTPException) as e:
            app.check_trade_ids(players, bad, 18)
        assert e.value.status_code == 400
    with pytest.raises(Exception):
        app.TradeSim(partner=7, give=[1], get=[100], sims=600)                          # capped at 500


def test_static_export_writes_trade_values_error_instead_of_failing():
    spec2 = importlib.util.spec_from_file_location("export_static2", ROOT / "dashboard" / "export_static.py")
    ex = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(ex)

    class FakeApp:
        HTTPException = app.HTTPException

        def __init__(self, exc):
            self.exc = exc

        def get_trade_values(self, team):
            raise self.exc

    msg = "The ages cache needs a refresh: run trade_eval.py --refresh-ages"
    assert ex.trade_values_or_error(FakeApp(app.HTTPException(409, msg)), 4) == {"__error": msg}
    out = ex.trade_values_or_error(FakeApp(ModuleNotFoundError("nba_api")), 4)
    assert "ModuleNotFoundError" in out["__error"]
