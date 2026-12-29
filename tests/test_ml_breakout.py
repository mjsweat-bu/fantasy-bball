"""Tests for fbb.ml.breakout (free agents whose role may grow): offline, no database."""
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "analysis"), str(ROOT / "src")]

from fbb.ml import breakout as bo  # noqa: E402

LINE = dict(pts=10.0, reb=4.0, ast=2.0, stl=0.8, blk=0.4, tov=1.2, fg3m=1.2, fgm=3.8, fga=8.2, ftm=1.4, fta=1.8)
D = pd.Timestamp("2026-12-21")          # a Monday
POOL = {"fg": 0.47, "ft": 0.78, "FG": (0.0, 1.0), "FT": (0.0, 1.0),
        **{c: (LINE[k], 1.0) for k, c in bo.LINE.items()}}      # a player with LINE is exactly average: z9 near 0
SCALE = (POOL, 5.0)


def games(pid, dates, minutes=20.0, pts=10.0, team="BOS", name=None):
    n = len(dates)
    m, p = np.broadcast_to(minutes, n), np.broadcast_to(pts, n)
    return pd.DataFrame([{"nba_player_id": pid, "espn_player_id": pid + 1000, "player_name": name or f"P{pid}", "team": team,
                          "game_date": d, **LINE, "minutes": float(a), "pts": float(b)} for d, a, b in zip(dates, m, p)])


def before(n, last=1):
    """n dates every other day, the newest `last` days before D."""
    return [D - pd.Timedelta(days=last + 2 * i) for i in range(n)][::-1]


def after(n, first=0):
    return [D + pd.Timedelta(days=first + 2 * i) for i in range(n)]


def test_inputs_use_only_games_before_the_day():
    past = games(1, before(8), minutes=[10] * 3 + [30] * 5, pts=[4] * 3 + [14] * 5)
    X = bo.inputs(past, D, POOL)
    r = X.loc[1]
    assert r["n_td"] == 8 and r["l5_minutes"] == 30 and r["td_minutes"] == pytest.approx(22.5)
    assert r["l5_z"] - r["td_z"] == pytest.approx(14 - (4 * 3 + 14 * 5) / 8)
    later = pd.concat([past, games(1, after(4), minutes=48, pts=50)])        # the day itself and after: never read
    pd.testing.assert_frame_equal(bo.inputs(later, D, POOL), X)


def test_inputs_need_five_games_and_a_recent_one_and_skip_dnps():
    box = pd.concat([games(1, before(4)), games(2, before(5)), games(3, before(6, last=8)), games(4, before(6, last=7)),
                     games(5, before(6), minutes=[0, 20, 20, 20, 20, 0])])
    assert list(bo.inputs(box, D, POOL).index) == [2, 4]


def test_outcomes_label():
    box = pd.concat([games(p, before(6)) for p in range(1, 7)] + [
        games(1, after(8), minutes=24, pts=16),                       # 8 games, +4 minutes, z +6: breaks out
        games(2, after(8), minutes=23.9, pts=16),                     # useful, but under 4 more minutes
        games(3, after(7), minutes=30, pts=16),                       # 7 games
        games(4, after(8), minutes=30, pts=14),                       # value under the line
        games(5, after(7) + [D + pd.Timedelta(days=28)], minutes=30, pts=16)])      # the 8th game is on day 29
    t = bo.outcomes(box, bo.inputs(box, D, POOL), D, *SCALE)
    assert t["grew"].to_dict() == {1: True, 2: False, 3: False, 4: False, 5: False, 6: False}
    assert t["useful"].to_dict() == {1: True, 2: True, 3: False, 4: False, 5: False, 6: False}
    assert t.loc[6, "n_fu"] == 0


def pool_rows(rows):
    return pd.DataFrame([{"nba_player_id": p, "espn_player_id": p + 1000, "player_name": f"P{p}", "fantasy_team_id": t,
                          "injury_status": s} for p, t, s in rows])


def test_alerts_rank_healthy_free_agents_only():
    box = pd.concat([games(1, before(6), minutes=[15] + [30] * 5), games(2, before(6), minutes=[15] + [34] * 5),
                     games(3, before(6)), games(4, before(6), minutes=[15] + [40] * 5), games(5, before(6), minutes=33),
                     games(6, before(6), minutes=12, team="LAL")])
    pool = pool_rows([(1, np.nan, "ACTIVE"), (2, np.nan, "OUT"), (3, np.nan, None), (4, 7, "ACTIVE"), (5, 9, "OUT"),
                      (6, np.nan, "DAY_TO_DAY")])
    a = bo.alerts(box, pool, D, 2027, SCALE).set_index("nba_player_id")
    assert set(a.index) == {1, 2, 3, 6}                                   # 4 and 5 are on rosters
    assert a.loc[1, "rank"] == 1 and pd.isna(a.loc[2, "rank"]) and a.loc[2, "chance"] > a.loc[1, "chance"]
    assert sorted(a["rank"].dropna()) == [1, 2, 3]
    assert a.loc[1, "teammates_out"] == "P5 (33 min), P2 (31 min)" and pd.isna(a.loc[6, "teammates_out"])
    assert a.loc[1, "asof_date"] == D.date() and a.reset_index()[bo.COLUMNS].shape[1] == len(bo.COLUMNS)


def test_chance_rises_with_recent_minutes():
    X = pd.DataFrame({"l5_z": [0, 0], "td_z": [-3, -3], "l5_minutes": [20, 30], "td_minutes": [20, 20], "n_td": [25, 25]})
    lo, hi = bo.chance(X)
    assert 0 < lo < hi < 1


def test_ddl_matches_the_columns_written():
    ddl = bo.DDL.read_text(encoding="utf-8")
    body = ddl[ddl.index("ml.breakout_alerts (") + 20:ddl.index("PRIMARY KEY")]
    assert [ln.split()[0] for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("--")] == bo.COLUMNS


def test_write_replaces_only_its_day(monkeypatch):
    extras = pytest.importorskip("psycopg2.extras")
    ran = []

    class Cur:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def execute(self, sql, params=None): ran.append((sql, params))

    class Conn(Cur):
        def cursor(self): return Cur()

    monkeypatch.setattr(extras, "execute_values", lambda cur, sql, values, page_size: ran.append((sql, values)))
    box = pd.concat([games(1, before(6)), games(2, before(6), team="LAL")])
    rows = bo.alerts(box, pool_rows([(1, np.nan, None), (2, np.nan, "OUT")]), D, 2027, SCALE)
    assert bo.write(rows, Conn(), D) == 2
    assert ran[1] == ("DELETE FROM ml.breakout_alerts WHERE asof_date = %s", (D.date(),))
    by_id = {v[1]: dict(zip(bo.COLUMNS, v)) for v in ran[2][1]}
    assert by_id[2]["rank"] is None and by_id[1]["rank"] == 1 and type(by_id[1]["rank"]) is int
    assert by_id[1]["injury_status"] is None and by_id[1]["teammates_out"] is None


def test_grade_waits_28_days_and_takes_one_list_a_week():
    box = pd.concat([games(1, before(6) + after(8), minutes=[20] * 6 + [30] * 8, pts=[10] * 6 + [16] * 8),
                     games(2, before(6) + after(8)), games(3, before(6) + after(8), pts=16)])
    pool = pool_rows([(1, np.nan, None), (2, np.nan, None), (3, np.nan, None)])
    days = [D, D + pd.Timedelta(days=1), D + pd.Timedelta(days=7)]
    rows = pd.concat([bo.alerts(box[box.game_date < d], pool, d, 2027, SCALE) for d in days])
    box = pd.concat([box, games(9, [D + pd.Timedelta(days=27)])])             # the last night's games are in
    early = bo.grade(rows, box, D + pd.Timedelta(days=28), SCALE)
    assert early["lists"] == [] and early["total"] is None and early["next_grade"] == dt.date(2027, 1, 19)
    assert early["open"][0] == {"date": D.date(), "n": 3, "played": 3, "on_pace": 1, "ready": dt.date(2027, 1, 19)}
    late = bo.grade(rows, box[box.nba_player_id != 9], D + pd.Timedelta(days=30), SCALE)      # box scores missing
    assert late["lists"] == []
    g = bo.grade(rows, box, D + pd.Timedelta(days=29), SCALE)
    assert [x["date"] for x in g["lists"]] == [D.date()] and g["next_grade"] == dt.date(2027, 1, 26)
    x = g["lists"][0]
    assert (x["n"], x["grew"], x["useful"], x["all_grew"], x["names"]) == (3, 1, 2, 1, ["P1"])
    assert g["total"]["expected"] == pytest.approx(rows[rows.asof_date == D.date()].chance.sum())


def test_grade_flags_half_the_expected_breakouts_after_enough_lists(monkeypatch):
    box = pd.concat([games(1, before(6) + after(8)), games(9, [D + pd.Timedelta(days=40)])])
    rows = bo.alerts(box[box.game_date < D], pool_rows([(1, np.nan, None)]), D, 2027, SCALE)
    today = D + pd.Timedelta(days=41)
    assert not bo.grade(rows, box, today, SCALE)["flag"]                     # nobody broke out, but one list is too few
    monkeypatch.setattr(bo, "FLAG_LISTS", 1)
    assert bo.grade(rows, box, today, SCALE)["flag"]


def test_payload_reports_a_missing_or_empty_table():
    def boom(*a, **k):
        raise RuntimeError("relation does not exist")
    p = bo.payload(2027, read=boom, read_file=boom)
    assert p["players"] == [] and p["track"] is None and p["note"] == "ml.breakout_alerts unavailable (RuntimeError)"
    p = bo.payload(2027, read=lambda sql: pd.DataFrame(), read_file=lambda f, **k: pd.DataFrame())
    assert p["note"] == "ml.breakout_alerts has no rows for 2027 yet"


def test_payload_hides_an_old_list_and_survives_a_grading_error():
    past = pd.DataFrame({"asof_date": [D.date()]})
    now = pd.DataFrame({"player_name": ["P1"], "injury_status": [np.nan]})

    def read(sql):
        if "core.player_games" in sql:
            raise RuntimeError("down")
        return past
    fresh = bo.payload(2027, D + pd.Timedelta(days=3), read, lambda f, **k: now, SCALE)
    assert fresh["players"] == [{"player_name": "P1", "injury_status": None}] and fresh["note"] is None
    assert fresh["track"] is None and "RuntimeError" in fresh["track_note"]
    old = bo.payload(2027, D + pd.Timedelta(days=4), read, lambda f, **k: now, SCALE)
    assert old["players"] == [] and "2026-12-21" in old["note"]


def test_in_season_matches_the_training_days():
    first, last = dt.date(2026, 10, 20), dt.date(2027, 4, 11)
    assert not bo.in_season(dt.date(2026, 11, 9), first, last) and bo.in_season(dt.date(2026, 11, 10), first, last)
    assert bo.in_season(dt.date(2027, 3, 15), first, last) and not bo.in_season(dt.date(2027, 3, 16), first, last)


def test_dashboard_sql_has_params():
    sql = (ROOT / "sql" / "analysis" / "dashboard_breakouts.sql").read_text(encoding="utf-8")
    assert "params AS (\n    SELECT 2027 AS season\n)" in sql and "LIMIT 10" in sql and bo.TOP == 10


def test_fit_recovers_the_inputs_scale():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"l5_z": rng.normal(-3, 3, 20000), "td_z": rng.normal(-5, 2, 20000), "l5_minutes": rng.normal(18, 6, 20000),
                      "td_minutes": rng.normal(17, 5, 20000), "n_td": rng.integers(5, 60, 20000)})
    X["grew"] = rng.random(len(X)) < bo.chance(X)
    coef = bo.fit(X)
    assert set(coef) == {"const", *bo.INPUTS}
    assert np.abs(bo.chance(X, coef) - bo.chance(X)).mean() < 0.01


def test_evaluate_reports_probability_metrics_on_later_seasons_only():
    pytest.importorskip("sklearn")
    rng, rows = np.random.default_rng(1), []
    for s in (2023, 2024, 2025):
        for w in range(8):
            X = pd.DataFrame({"l5_z": rng.normal(-3, 3, 150), "td_z": rng.normal(-5, 2, 150), "l5_minutes": rng.normal(20, 6, 150),
                              "td_minutes": rng.normal(17, 5, 150), "n_td": rng.integers(5, 60, 150)})
            rows.append(X.assign(season=s, D=pd.Timestamp(f"{s}-01-01") + pd.Timedelta(weeks=w), grew=rng.random(150) < bo.chance(X)))
    t = pd.concat(rows, ignore_index=True).assign(useful=lambda x: x["grew"])
    ev = bo.evaluate(t, test_seasons=(2024, 2025), boots=50)
    m, last5, const = (ev["all_rows"][k] for k in ("model", "last5", "constant"))
    assert set(ev["predictions"]["season"]) == {2024, 2025} and len(ev["predictions"]) == 2400
    assert m["auc"] > last5["auc"] > 0.5 and set(const) == {"logloss", "brier"}
    assert m["logloss"] < const["logloss"] and m["brier"] < const["brier"]


def test_probability_metrics_by_hand():
    pytest.importorskip("sklearn")
    m = bo.probability_metrics([True, False], [0.8, 0.4])
    assert m["brier"] == pytest.approx((0.04 + 0.16) / 2) and m["auc"] == 1
    assert m["logloss"] == pytest.approx(-(np.log(0.8) + np.log(0.6)) / 2)


def test_refresh_never_fails_on_breakouts(monkeypatch, capsys):
    pytest.importorskip("nba_api")
    from fbb import refresh
    monkeypatch.setattr(bo, "score", lambda: 1 / 0)
    refresh.serve_breakouts()
    assert "breakout alerts not scored: ZeroDivisionError" in capsys.readouterr().out


def test_lasting_counts_each_listed_player_once_by_age():
    X = dict(l5_z=0.0, td_z=0.0, l5_minutes=20.0, td_minutes=20.0, n_td=10)
    t = pd.DataFrame([dict(nba_player_id=p, season=2022, D=d, **X) for p in (1, 2, 3) for d in ("a", "b")])
    ages = {1: 22, 2: 24, 3: 33}
    vary = lambda k: {c: v * (1 + (k * (n + 2) % 7) / 50) for n, (c, v) in enumerate({bo.LINE[x]: LINE[x] for x in LINE}.items())}   # noqa: E731
    # two years on, 1 and 3 still play; 200 others are better than 3
    seasons = pd.DataFrame([dict(PLAYER_ID=p, season=2022, AGE=a, GP=50, **vary(p)) for p, a in ages.items()]
                           + [dict(PLAYER_ID=p, season=2024, AGE=30, GP=50, **{c: v * times for c, v in vary(p).items()})
                              for p, times in [(1, 3.0), (3, 0.1)] + [(100 + k, 1.0) for k in range(200)]])
    out = bo.lasting(t, seasons)
    assert out.loc["25 or younger"].tolist() == [2, 0.5] and out.loc["29 or older"].tolist() == [1, 0.0]
