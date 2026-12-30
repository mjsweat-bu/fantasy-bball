"""dashboard/api/app.py helpers (offline). Skipped where FastAPI isn't installed (slim cloud install)."""
import importlib.util
import math
import re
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


def test_static_export_asks_espn_again_when_a_request_fails(monkeypatch):
    """One dropped connection used to cost a team its lineup for the day."""
    import requests
    spec2 = importlib.util.spec_from_file_location("export_static8", ROOT / "dashboard" / "export_static.py")
    ex = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(ex)
    waits = []
    monkeypatch.setattr(ex.time, "sleep", waits.append)

    def client(*answers):
        left = list(answers)

        class Fake:
            def league_get(self, params=None):
                a = left.pop(0)
                if isinstance(a, Exception):
                    raise a
                return a
        return ex.CachedRequests(Fake())

    dropped, busy = requests.ConnectionError("reset"), ex.ESPNUnknownError("ESPN returned an HTTP 503")
    assert client(dropped, busy, {"ok": 1}).league_get(params={}) == {"ok": 1} and waits == [2, 4]
    with pytest.raises(requests.ConnectionError):                           # ESPN is down: give up after the fourth try
        client(*[dropped] * 4).league_get(params={})
    waits.clear()
    with pytest.raises(KeyError):                                           # a bug isn't tried again
        client(KeyError("schedule"), {"ok": 1}).league_get(params={})
    assert not waits

def test_player_map_sql_has_params_and_windows():
    sql = (ROOT / "sql" / "analysis" / "dashboard_player_map.sql").read_text(encoding="utf-8")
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
    sql = (ROOT / "sql" / "analysis" / "dashboard_trade_players.sql").read_text(encoding="utf-8")
    assert "params AS (\n    SELECT 2027 AS season\n)" in sql
    assert "'ratings' -> '0' ->> 'totalRating'" in sql and "season_type = 'Regular Season'" in sql


def test_trade_values_carry_similar_players_or_the_reason(monkeypatch):
    import similar_players
    import trade_values
    monkeypatch.setattr(app, "check_team", lambda team, teams=None: team)
    monkeypatch.setattr(app, "dynasty_values", lambda: "V")
    monkeypatch.setattr(app, "trade_model", lambda: None)
    monkeypatch.setattr(trade_values, "build", lambda season, m, dyn: {"players": []})
    monkeypatch.setattr(similar_players, "build", lambda proj, note=None: {"proj": proj, "note": note})
    for proj, fallback in (("P", None), (None, "stale")):
        monkeypatch.setattr(app, "projections", lambda kind: (proj, {"fallback": fallback}))
        app._cache.clear()
        assert app.get_trade_values(team=4) == {"players": [], "similar": {"proj": proj, "note": fallback}}
    app._cache.clear()


def test_pages_that_suggest_drops_fail_without_long_term_values_and_the_others_go_on(monkeypatch):
    import dynasty
    import roster_report
    monkeypatch.setattr(app, "check_team", lambda team, teams=None: team)
    monkeypatch.setattr(app, "projections", lambda kind: ("P", {"version": "3", "fallback": None}))
    monkeypatch.setattr(roster_report, "load", lambda *a: pytest.fail("no advice without knowing the franchise players"))
    broken = lambda *a: (_ for _ in ()).throw(ConnectionError("database asleep"))   # noqa: E731
    for model, load in ((broken, None), (lambda: "M", broken)):                     # either step can fail
        monkeypatch.setattr(app, "trade_model", model)
        monkeypatch.setattr(dynasty, "load", load)
        app._cache.clear(); app._memo.clear()
        for page in (app.get_roster, app.get_trade_values):
            with pytest.raises(ConnectionError):
                page(team=4)
        values, why = app.try_dynasty_values()
        assert values.rank == {} and "ConnectionError" in why
    app._cache.clear(); app._memo.clear()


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


def test_league_endpoint_checks_team_caches_and_is_json_safe(monkeypatch):
    import pandas as pd
    sys.path.insert(0, str(ROOT / "analysis"))
    import league_state
    calls = []

    def fake_build(season):
        calls.append(season)
        return {"season": season, "as_of": pd.Timestamp("2026-12-10T03:00Z"), "managers": [{"team_name": "X", "luck": np.float64("nan")}]}
    monkeypatch.setattr(league_state, "build", fake_build)
    monkeypatch.setattr(app, "league_teams", lambda: [{"team_id": 4}])
    app._cache.clear()
    out = app.get_league(team=4)
    assert app.get_league(team=4) is out and calls == [app.SEASON]     # one build per 5 minutes, any team
    assert out["as_of"].startswith("2026-12-10T03:00") and out["managers"][0]["luck"] is None
    with pytest.raises(app.HTTPException):
        app.get_league(team=99)
    app._cache.clear()


def test_static_export_writes_league_error_instead_of_failing():
    spec2 = importlib.util.spec_from_file_location("export_static3", ROOT / "dashboard" / "export_static.py")
    ex = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(ex)

    class FakeApp:
        def get_league(self, team):
            raise RuntimeError("database asleep")

    assert ex.league_or_error(FakeApp(), 4) == {
        "__error": "couldn't build the league page (RuntimeError: database asleep)", "__failed": True}


def test_static_export_tells_a_crash_from_a_day_with_nothing_to_decide(monkeypatch, capsys):
    """A crash ends the site run red (the workflow's job "problems"). The run's log is public: no message in it."""
    spec2 = importlib.util.spec_from_file_location("export_static6", ROOT / "dashboard" / "export_static.py")
    ex = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(ex)
    errors = {4: app.lineup.LineupError("no NBA games"), 7: ValueError("no answer from db-host.example")}

    class FakeApp:
        lineup = app.lineup

        def lineup_result(self, team, date, avail, sims):
            raise errors[team]
    monkeypatch.setattr(ex, "_worker_setup", FakeApp)
    _, out = ex.run_day("2026-12-23", [4, 7], 100)
    assert out[4] == {"__error": "no NBA games"}
    assert out[7] == {"__error": "couldn't compute this day (ValueError: no answer from db-host.example)", "__failed": True}
    log = capsys.readouterr().out
    assert log.startswith("::warning::couldn't compute this day: ValueError at test_dashboard_api.py:")
    assert log.count("\n") == 1 and "db-host" not in log


def test_static_export_counts_crashed_files_for_the_workflow(tmp_path, monkeypatch, capsys):
    """`failed=N` turns the site run red after publishing. A page with a reason to be empty doesn't count."""
    spec2 = importlib.util.spec_from_file_location("export_static9", ROOT / "dashboard" / "export_static.py")
    ex = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(ex)

    class FakeApp:                              # no game days, so no worker starts
        HTTPException, clean = app.HTTPException, staticmethod(app.clean)
        broken = quiet = ()

        def __getattr__(self, name):
            def get(**kwargs):
                if name in self.broken:
                    raise RuntimeError("no answer from db-host.example")
                if name in self.quiet:
                    raise app.HTTPException(409, "ages cache")
                return {"get_teams": {"default": 4, "teams": [{"team_id": 4}, {"team_id": 7}]}, "get_schedule": []}.get(name, {})
            return get

    fake, output = FakeApp(), tmp_path / "output"
    monkeypatch.setattr(ex, "_worker_setup", lambda: fake)
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    for fake.broken, fake.quiet in (((), ("get_roster",)), (("get_league", "get_roster"), ())):
        ex.main(["--out", str(tmp_path / "plain")])
    assert output.read_text(encoding="utf-8") == "failed=0\nfailed=3\n"
    log = capsys.readouterr().out
    assert log.endswith("FAILED, shown as an error on the page: league.json, roster_4.json, roster_7.json\n") and "db-host" not in log


def test_days_without_a_fantasy_week_are_not_simulated():
    """From February on, the next two weeks reach playoff days ESPN hasn't given a week yet. They made the weeks floats
    (waivers_4_17.0.json, which the page never asks for) and then stopped the whole export."""
    spec2 = importlib.util.spec_from_file_location("export_static7", ROOT / "dashboard" / "export_static.py")
    ex = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(ex)
    rows = [{"game_date": f"2027-02-{d}", "matchup_period": w} for d, w in ((13, 17.0), (14, 17.0), (14, 17.0), (15, None), (16, None))]
    days, weeks = ex.plan_days(rows, 8)
    assert days == [("2027-02-13", 17), ("2027-02-14", 17)] and [type(w) for w in weeks] == [int]
    assert ex.plan_days(rows[3:], 8) == ex.plan_days([], 8) == ([], [])          # the export goes on without lineups
    sql = (ROOT / "sql" / "analysis" / "dashboard_schedule.sql").read_text(encoding="utf-8")
    assert "matchup_period IS NOT NULL" in sql


def test_site_leak_check_passes_ciphertext_and_catches_plain_files(tmp_path):
    """Every published data file must be {"iv", "ct"} and the manifest only its four keys: a plain league.json,
    a plain lineup file (none of the old grep's keys in it) or an extra manifest key fails the build."""
    import json
    sys.path.insert(0, str(ROOT / "tests"))
    import site_leak
    import test_league_state as t
    data = site_leak.data_dir(tmp_path)
    (data / "lineup_4_2026-12-22.json").write_text(json.dumps({"iv": "AAAA", "ct": "BBBB"}), encoding="utf-8")
    assert site_leak.run(tmp_path) == (0, "")

    league = json.dumps(app.clean(t.ls.payload(t.seasons(), t.teams(), t.matchups(), t.cats(), t.bench(), 2026)))
    (data / "league.json").write_text(league, encoding="utf-8")
    (data / "lineup_4_2026-12-23.json").write_text(json.dumps({"date": "2026-12-23", "players": [{"name": "X"}]}), encoding="utf-8")
    code, out = site_leak.run(tmp_path)
    assert code == 1 and "league.json" in out and "lineup_4_2026-12-23.json" in out
    assert "lineup_4_2026-12-22.json" not in out

    for f in ("league.json", "lineup_4_2026-12-23.json"):
        (data / f).unlink()
    (data / "manifest.json").write_text(json.dumps({**site_leak.MANIFEST, "teams": ["Owner A"]}), encoding="utf-8")
    code, out = site_leak.run(tmp_path)
    assert code == 1 and "manifest.json" in out


def test_load_projections_model_blend_and_fallbacks():
    import pandas as pd
    from fbb.ml import projections as ml_proj

    def missing_table(sql):
        raise RuntimeError('relation "ml.player_projections" does not exist')   # what runs today
    proj, src = app.load_projections("model", lambda: ml_proj.load(read=missing_table))
    assert proj is None and src["used"] == "blend" and src["requested"] == "model"
    assert "unavailable" in src["fallback"] and src["note"].startswith("blend (fallback: ")

    def boom():
        raise ConnectionError("second read failed")
    assert app.load_projections("model", boom)[1]["fallback"].startswith("model projections unreadable")

    rows = pd.DataFrame({"espn_player_id": [1], "game_date": ["2026-12-18"], "p_play": [0.9], "minutes": [30.0]})
    served = ml_proj.Projections(rows, "3", pd.Timestamp("2026-12-18T10:00Z"))
    proj, src = app.load_projections("model", lambda: (served, served.label))
    assert proj is served and src["used"] == "model" and src["version"] == "3" and src["fallback"] is None
    assert src["note"] == f"model {served.label}"

    proj, src = app.load_projections("blend", lambda: pytest.fail("blend never reads the table"))
    assert proj is None and src["used"] == "blend" and src["fallback"] is None
    with pytest.raises(app.HTTPException):
        app.load_projections("espn")


def test_lineup_and_waivers_pass_projections_and_report_source(monkeypatch):
    sys.path.insert(0, str(ROOT / "analysis"))
    import daily_lineup
    from fbb import espn_live
    src = {"requested": "model", "used": "blend", "version": None, "fallback": "ml.player_projections unavailable",
           "note": "blend (fallback: ml.player_projections unavailable)"}
    seen = {}
    monkeypatch.setattr(app, "league_teams", lambda: [{"team_id": 4, "team_name": "Ann L."}, {"team_id": 7, "team_name": "Bo K."}])
    monkeypatch.setattr(app, "projections", lambda kind="model": (None, {**src, "requested": kind}))
    monkeypatch.setattr(app, "lineup_payload", lambda R: {"date": R["date"]})

    def fake_analyze(team, date, overrides, sims, proj, proj_note):
        seen["lineup"] = (proj, proj_note)
        return {"date": date, "blend_players": []}
    monkeypatch.setattr(app.lineup, "analyze", fake_analyze)

    monkeypatch.setattr(app, "try_dynasty_values", lambda: ("V", "why"))

    def fake_build(live, team, week_no, avail, keep, proj, proj_note, names, dynasty, dynasty_note):
        seen["waivers"], seen["dynasty"] = (proj, proj_note), (dynasty, dynasty_note)
        seen["names"] = names                                           # owner labels, not ESPN team names
        return "md", {"win": 0.5, "pickups": []}
    monkeypatch.setattr(daily_lineup, "build", fake_build)
    monkeypatch.setattr(espn_live, "LiveLeague", lambda season: None)
    app._cache.clear()

    out = app.get_lineup(date="2026-12-18", sims=500, avail=None, team=4)
    assert out["proj_source"]["fallback"] and out["blend_players"] == []
    assert seen["lineup"] == (None, src["note"])
    w = app.get_waivers(week=None, avail=None, keep=None, team=4)
    assert w["proj_source"]["used"] == "blend" and seen["waivers"] == (None, src["note"])
    assert seen["names"] == {4: "Ann L.", 7: "Bo K."} and seen["dynasty"] == ("V", "why")
    assert app.get_lineup(date="2026-12-18", sims=500, avail=None, team=4, proj="blend")["proj_source"]["requested"] == "blend"
    with pytest.raises(app.HTTPException):
        app.get_lineup(date="2026-12-18", sims=500, avail=None, team=4, proj="espn")
    app._cache.clear()


def test_model_health_endpoint_checks_team_and_caches(monkeypatch):
    sys.path.insert(0, str(ROOT / "analysis"))
    import model_health
    import similar_health
    monkeypatch.setattr(app, "league_teams", lambda: [{"team_id": 4}])
    monkeypatch.setattr(similar_health, "payload", lambda season: {"windows": []})
    calls = []
    monkeypatch.setattr(model_health, "payload", lambda season: calls.append(season) or {"windows": [], "note": "x"})
    app._cache.clear()
    want = {"windows": [], "note": "x", "similar": {"windows": []}}
    assert app.get_model_health(team=4) == want
    assert app.get_model_health(team=4) == want and calls == [app.SEASON]
    with pytest.raises(app.HTTPException):
        app.get_model_health(team=99)
    app._cache.clear()


def test_breakouts_endpoint_adds_fit_and_long_term_value(monkeypatch):
    import dynasty
    import similar_players
    from fbb.ml import breakout
    monkeypatch.setattr(app, "league_teams", lambda: [{"team_id": 4}])
    monkeypatch.setattr(app, "projections", lambda kind: ("P", {}))
    monkeypatch.setattr(similar_players, "fit_vectors", lambda proj, ids: {"proj": proj, "ids": ids})
    monkeypatch.setattr(app, "try_dynasty_values", lambda: ("V", None))
    monkeypatch.setattr(dynasty, "outlook", lambda v, ids: [v, ids])
    for players, fit in (([{"espn_player_id": 7}], {"proj": "P", "ids": [7]}), ([], None)):
        monkeypatch.setattr(breakout, "payload", lambda season: {"players": players})
        app._cache.clear()
        assert app.get_breakouts(team=4) == {"players": players, "fit": fit, "long_term": ["V", [p["espn_player_id"] for p in players]]}
    monkeypatch.setattr(breakout, "payload", lambda season: {"players": [{"espn_player_id": 7}]})
    monkeypatch.setattr(similar_players, "fit_vectors", lambda proj, ids: 1 / 0)          # the list still shows
    monkeypatch.setattr(app, "try_dynasty_values", lambda: (dynasty.Values(), "unavailable"))
    app._cache.clear()
    assert app.get_breakouts(team=4) == {"players": [{"espn_player_id": 7}], "fit": None, "long_term": None}
    app._cache.clear()


def test_roster_endpoint_shares_the_league_part_and_says_why_there_is_no_report(monkeypatch):
    import roster_report
    monkeypatch.setattr(app, "league_teams", lambda: [{"team_id": 4}, {"team_id": 7}])
    monkeypatch.setattr(app, "trade_model", lambda: "M")
    monkeypatch.setattr(app, "dynasty_values", lambda: "V")
    monkeypatch.setattr(app, "projections", lambda kind: ("P", {"version": "3", "fallback": None}))
    loads = []
    monkeypatch.setattr(roster_report, "load", lambda season, today, proj, m, dyn: loads.append((proj, m, dyn)) or ("S", "W", 18, date(2026, 12, 23)))
    monkeypatch.setattr(roster_report, "report", lambda S, m, weeks, team, spots, now: {"team": team, "players": [S, weeks, spots]})
    app._cache.clear(); app._memo.clear()
    for t in (4, 7, 4):
        out = app.get_roster(team=t)
        assert out["team"] == t and out["players"] == ["S", "W", 18] and out["model"] == "3" and out["as_of"] == "2026-12-23"
    assert loads == [("P", "M", "V")]
    monkeypatch.setattr(app, "projections", lambda kind: (None, {"version": None, "fallback": "table is stale"}))
    out = app.get_roster(team=4)
    assert out["note"] == "table is stale" and out["players"] == [] and out["moves"] == []
    with pytest.raises(app.HTTPException):
        app.get_roster(team=99)
    app._cache.clear(); app._memo.clear()


def test_static_export_writes_roster_error_instead_of_failing():
    spec2 = importlib.util.spec_from_file_location("export_static5", ROOT / "dashboard" / "export_static.py")
    ex = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(ex)

    class FakeApp:
        HTTPException = app.HTTPException

        def __init__(self, error):
            self.error = error

        def get_roster(self, team):
            raise self.error

    assert ex.roster_or_error(FakeApp(RuntimeError("database asleep")), 4) == {
        "__error": "couldn't build the roster report (RuntimeError: database asleep)", "__failed": True}
    assert ex.roster_or_error(FakeApp(app.HTTPException(409, "ages cache")), 4) == {"__error": "ages cache"}


def test_model_health_is_the_last_tab():
    src = (ROOT / "dashboard" / "web" / "src" / "App.tsx").read_text(encoding="utf-8")
    tabs = re.findall(r'\["(\w+)", "[^"]+"\]', src[src.index("const TABS"):src.index("];", src.index("const TABS"))])
    assert "breakouts" in tabs and tabs[-1] == "model"


def test_static_export_writes_model_health_error_instead_of_failing():
    spec2 = importlib.util.spec_from_file_location("export_static4", ROOT / "dashboard" / "export_static.py")
    ex = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(ex)

    class FakeApp:
        def get_model_health(self, team):
            raise RuntimeError("database asleep")

    class OkApp:
        def get_model_health(self, team):
            return {"windows": []}

    assert ex.model_health_or_error(FakeApp(), 4) == {
        "__error": "couldn't build the model health page (RuntimeError: database asleep)", "__failed": True}
    assert ex.model_health_or_error(OkApp(), 4) == {"windows": []}


def _spa_client(tmp_path):
    """A test app with the API's host check and the SPA catch-all over a fake dist/, with a secret
    .env next to it (where the repo's .env sits relative to dashboard/web/dist)."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from starlette.middleware.trustedhost import TrustedHostMiddleware

    dist = tmp_path / "dashboard" / "web" / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>index</html>", encoding="utf-8")
    (dist / "logo.svg").write_text("<svg/>", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=leaked", encoding="utf-8")
    try:
        (dist / "link.txt").symlink_to(tmp_path / ".env")
    except OSError:                         # Windows allows links only in developer mode: there, /link.txt is no file
        pass
    test_app = FastAPI()
    test_app.add_middleware(TrustedHostMiddleware, allowed_hosts=app.ALLOWED_HOSTS)
    app.mount_spa(test_app, dist)
    return TestClient(test_app, base_url="http://localhost")


def test_spa_route_never_serves_files_outside_dist(tmp_path):
    client = _spa_client(tmp_path)
    absolute = "/%2F" + str(tmp_path / ".env").lstrip("/")
    for path in ["/..%2F..%2F..%2F.env", "/..%2f..%2f..%2f.env", absolute, "/link.txt", "/does/not/exist"]:
        r = client.get(path)
        assert r.status_code == 200 and r.text == "<html>index</html>", path
        assert "leaked" not in r.text
    assert client.get("/logo.svg").text == "<svg/>"
    assert client.get("/").text == "<html>index</html>"


def test_api_rejects_other_hosts(tmp_path):
    client = _spa_client(tmp_path)
    assert client.get("/", headers={"host": "127.0.0.1:8000"}).status_code == 200
    assert client.get("/", headers={"host": "evil.example"}).status_code == 400


def test_team_labels_map_team_ids_to_owner_labels(monkeypatch):
    monkeypatch.setattr(app, "league_teams", lambda: [{"team_id": 4, "team_name": "Ann L."}, {"team_id": 7, "team_name": "Bo K."}])
    assert app.team_labels() == {4: "Ann L.", 7: "Bo K."}


def test_lineup_payload_explains_each_player_by_category(monkeypatch):
    monkeypatch.setattr(app, "team_labels", lambda: {4: "Me", 7: "Them"})
    L, n = app.lineup, len(app.lineup.LINE)
    line = np.ones(n)
    cats = lambda *v: np.array(v, float)
    # A starts (best = {A}); B is on the bench; best without A starts B; best with B is {B}
    best = {"set": (0,), "slots": ["PG"], "p_win": 0.6, "cats": 5.0, "my_mean": line,
            "per_cat": cats(.5, .5, .7, .5, .5, .6, .4, .5, .5)}
    only_b = {"set": (1,), "slots": ["PG"], "p_win": 0.55, "cats": 4.8, "my_mean": line,
              "per_cat": cats(.5, .6, .5, .5, .5, .5, .5, .5, .5)}
    player = lambda name: {"name": name, "pro": 1, "line": line, "elig": ["PG"], "status": "ACTIVE",
                           "p_play": 1.0, "slot": L.BENCH_SLOT, "z": {"z9": 0.0}}
    R = {"cands": [player("A"), player("B")], "best": best, "target": 10,
         "marginal": [{"player": "A", "start": True, "with": best, "without": only_b, "if_out": ["B"]},
                      {"player": "B", "start": False, "with": only_b, "without": best, "if_out": []}],
         "games": {1: {10: ("2026-12-22T19:00:00", "BOS", True)}}, "sims_for": lambda s: {"win": np.ones(4)},
         "compared": {}, "sims": 4, "mine": [], "has_game": lambda pro, sp: True, "live": False,
         "now": "2026-12-22T12:00:00", "target_date": date(2026, 12, 22), "mp": 9, "team": 4, "opp_id": 7,
         "sp_dates": {1: date(2026, 12, 21), 7: date(2026, 12, 27)}, "lo": 1, "hi": 7,
         "tot_opp": np.ones((4, n)), "locked": [], "unknown": [], "locks": {0}, "tossups": set()}
    a, b = app.lineup_payload(R)["players"]
    assert a["start"] == "PG" and a["cats_with"]["AST"] == 0.7 and a["cats_without"]["REB"] == 0.6
    assert a["cats_with"]["3PM"] == 0.6 and a["cats_with"]["TO"] == 0.4     # sim order mapped to names
    assert a["would_bench"] == [] and b["would_bench"] == ["A"]
    assert b["cats_with"]["REB"] == 0.6 and b["cats_without"]["AST"] == 0.7


def test_lineup_payload_keeps_locked_starters_off_the_bench_list(monkeypatch):
    """Starters whose game has tipped hold their slots: not in "Bench" moves, listed with their slots instead."""
    sys.path.insert(0, str(ROOT / "tests"))
    import test_lineup as tl
    R = tl.run_analyze(monkeypatch, tl.FakeESPN(*tl.locked_rosters()))
    monkeypatch.setattr(app, "team_labels", lambda: {4: "Owner A", 2: "Owner B"})
    out = app.lineup_payload(R)
    assert not {"P1", "P2", "P3"} & set(out["moves"]["bench"])
    assert out["locked_starters"] == [{"slot": "PG", "name": "P1"}, {"slot": "SG", "name": "P2"},
                                      {"slot": "UT", "name": "P3"}]
    assert len(out["recommended"]["lineup"]) + len(out["locked_starters"]) <= 7
    assert {x["slot"] for x in out["recommended"]["lineup"]} <= {"SF", "PF", "C", "UT"}
