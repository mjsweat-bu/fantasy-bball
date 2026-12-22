"""fbb.ml.score (serving the champion) and fbb.ml.projections (reading it back), offline: the as-of builder on
test_ml_features' synthetic NBA with stand-in predictors, the table write on a fake connection, the live comparison
and the reader's fallbacks on hand-made frames."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from fbb.ml import backtest as B
from fbb.ml import features as F
from fbb.ml import projections as PR
from fbb.ml import score as S

import test_ml_features as T  # noqa: E402

DAY = 14
ASOF = pd.Timestamp(T.STARTS[T.SEASON] + dt.timedelta(days=DAY))


def team_schedule(pg):
    """core.team_schedule-like rows (one per team per game) from the synthetic box scores."""
    return pg[["season", "game_id", "game_date", "team", "opponent", "is_home"]].drop_duplicates(["game_id", "team"])


@pytest.fixture(scope="module")
def nba():
    pg, ps, pos = T.make_player_games(), T.make_player_seasons(), T.make_positions()
    pg = pg.assign(espn_player_id=pg["nba_player_id"] + 1000.0)
    sched = S.schedule_frame(team_schedule(pg[pg["season"] == T.SEASON]), T.CONF)
    return pg, ps, pos, sched


def fake_model(games):
    """Stand-in pyfunc output: depends on the row (min_ewm, opponent, b2b) so mix-ups show."""
    base = games["min_ewm"].fillna(10.0).to_numpy()
    out = pd.DataFrame({"p_play": 0.9 - 0.1 * games["is_b2b"].to_numpy(), "minutes": base}, index=games.index)
    for i, s in enumerate(S.STATS):
        out[s] = base / 10 + i
    for q, c in zip((0.6, 1.0, 1.4), S.QCOLS):
        out[c] = base * q
    return out


def fake_v0(build, rows):
    out = pd.DataFrame({"p_play": 0.8, "minutes": rows["min_ewm"].fillna(5.0)}, index=rows.index)
    for s in S.STATS:
        out[s] = rows["min_ewm"].fillna(5.0) / 20
    return out


def rows_for(pg, ps, pos, sched, days=5):
    return S.projection_rows(pg, ps, pos, T.SEASON, ASOF, days, sched, fake_model, fake_v0, T.CONF)


def test_schedule_from_team_schedule_matches_the_backtests(nba):
    pg, _, _, sched = nba
    ref = B.season_schedule(pg, T.SEASON, T.CONF)
    m = ref.merge(sched, on=["game_id", "team"], suffixes=("", "_s"))
    assert len(m) == len(ref) == len(sched)
    assert (m["game_date"] == m["game_date_s"]).all() and (m["opponent"] == m["opponent_s"]).all()
    for c in B.SCHEDULE_COLS:
        assert T.frame_equal(m[c], m[f"{c}_s"]), c


def test_load_schedule_leaves_postponed_games_out(monkeypatch):
    # a postponed game left in makes the team's next game a fake back-to-back in the served rest features
    import fbb.db
    seen = []
    monkeypatch.setattr(fbb.db, "read_sql", lambda sql: seen.append(" ".join(sql.split())) or pd.DataFrame())
    S.load_schedule(2027)
    assert "FROM core.team_schedule WHERE season = 2027 AND NOT postponed" in seen[0]


def test_rows_cover_the_horizon_once_per_player_game_and_version(nba):
    pg, ps, pos, sched = nba
    rows = rows_for(pg, ps, pos, sched)
    assert set(rows["arm"]) == {"model", "v0"}
    assert rows["game_date"].min() >= ASOF and rows["game_date"].max() <= ASOF + pd.Timedelta(days=4)
    assert not rows.duplicated(["arm", "nba_player_id", "game_id"]).any()
    assert (rows["asof_date"] == ASOF).all()
    # everyone with a box score this season before the as-of day, each on his own team's scheduled games
    before = pg[(pg["season"] == T.SEASON) & (pd.to_datetime(pg["game_date"]) < ASOF)]
    assert set(rows["nba_player_id"]) <= set(before["nba_player_id"])
    team_games = sched[sched["game_date"].between(ASOF, ASOF + pd.Timedelta(days=4))]
    for (pid, team), g in rows[rows["arm"] == "model"].groupby(["nba_player_id", "team"]):
        assert set(g["game_id"]) == set(team_games.loc[team_games["team"] == team, "game_id"])
    # v0 predicts the as-of row and carries it to every game; the model reads each game's row
    v0 = rows[rows["arm"] == "v0"]
    assert (v0.groupby("nba_player_id")["pts"].nunique() == 1).all()
    assert rows.loc[rows["arm"] == "v0", S.QCOLS].isna().all().all()


def test_rows_never_read_box_scores_of_the_asof_day_or_later(nba):
    pg, ps, pos, sched = nba
    a = rows_for(pg, ps, pos, sched)
    pg2 = pg.copy()
    late = (pg2["season"] == T.SEASON) & (pd.to_datetime(pg2["game_date"]) >= ASOF)
    for col in ["pts", "reb", "ast", "fga", "fgm", "minutes"]:
        pg2.loc[late, col] = pg2.loc[late, col] * 3 + 1
    pd.testing.assert_frame_equal(a, rows_for(pg2, ps, pos, sched))


def test_finish_labels_versions_and_orders_columns(nba):
    pg, ps, pos, sched = nba
    out = S.finish(rows_for(pg, ps, pos, sched, days=2), "3", "run123", "2026-12-18T12:00:00Z")
    assert list(out.columns) == S.COLUMNS
    assert set(out["model_version"]) == {"3", "v0"}
    assert (out.loc[out["model_version"] == "3", "model_run_id"] == "run123").all()
    assert out.loc[out["model_version"] == "v0", "model_run_id"].isna().all()
    assert isinstance(out["game_date"].iloc[0], dt.date)


def test_champion_on_another_feature_version_is_refused():
    S.check_champion({"feature_version": str(F.FEATURE_VERSION)}, "x")
    with pytest.raises(RuntimeError, match="features v6"):
        S.check_champion({"feature_version": "6"}, "fbb-projection@champion (v2)")


class FakeCursor:
    def __init__(self, log, newest=None):
        self.log, self.newest = log, newest

    def execute(self, sql, params=None):
        self.log.append((sql.strip().split()[0], params))

    def fetchone(self):
        return (self.newest,)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeConn:
    def __init__(self, newest=None):
        self.log, self.committed, self.newest = [], False, newest

    def cursor(self):
        return FakeCursor(self.log, self.newest)

    def __enter__(self):
        return self

    def __exit__(self, exc, *a):
        self.committed = exc is None
        return False


def test_write_replaces_rows_from_the_asof_day_in_one_transaction(nba, monkeypatch):
    import psycopg2.extras
    pg, ps, pos, sched = nba
    out = S.finish(rows_for(pg, ps, pos, sched, days=2), "3", "run123", "2026-12-18T12:00:00Z")
    got = {}
    monkeypatch.setattr(psycopg2.extras, "execute_values",
                        lambda cur, sql, values, page_size: got.update(sql=sql, values=values))
    conn = FakeConn()
    assert S.write(out, conn, ASOF, today=ASOF) == len(out)
    assert [x[0] for x in conn.log] == ["--", "SELECT", "DELETE"]  # the DDL file (a comment first), newest asof, delete
    assert conn.log[2][1] == (ASOF.date(),) and conn.committed
    assert got["sql"].startswith(f"INSERT INTO {S.TABLE} ({', '.join(S.COLUMNS)})")
    first = got["values"][0]
    assert len(first) == len(S.COLUMNS) and all(not isinstance(v, (np.generic,)) for v in first)
    v0 = [v for v in got["values"] if v[2] == "v0"][0]
    assert v0[S.COLUMNS.index("minutes_p10")] is None                # NaN -> NULL


def test_compare_by_hand():
    d = pd.Timestamp("2026-12-01")
    line = {s: 1.0 for s in S.STATS}
    proj = pd.DataFrame([
        {"nba_player_id": 1, "game_date": d, "team": "AAA", "model_version": "3", "p_play": 0.8, "minutes": 30, **line},
        {"nba_player_id": 1, "game_date": d, "team": "AAA", "model_version": "v0", "p_play": 0.5, "minutes": 20, **line},
        {"nba_player_id": 2, "game_date": d, "team": "AAA", "model_version": "3", "p_play": 0.2, "minutes": 10, **line},
        {"nba_player_id": 2, "game_date": d, "team": "AAA", "model_version": "v0", "p_play": 0.5, "minutes": 10, **line},
        {"nba_player_id": 3, "game_date": d, "team": "ZZZ", "model_version": "3", "p_play": 0.9, "minutes": 10, **line},
        {"nba_player_id": 3, "game_date": d, "team": "ZZZ", "model_version": "v0", "p_play": 0.9, "minutes": 10, **line},
    ])
    actual = pd.DataFrame([{"nba_player_id": 1, "team": "AAA", "game_date": d, "minutes": 32.0,
                            **{s: 2.0 for s in S.STATS}}])           # 2 sat (DNP); ZZZ didn't play: dropped
    t = S.compare_frame(proj, actual).set_index("model_version")
    assert t.loc["3", "rows"] == 2 and t.loc["3", "played"] == 1
    assert t.loc["3", "pplay_brier"] == pytest.approx(((0.8 - 1) ** 2 + 0.2 ** 2) / 2)
    assert t.loc["v0", "pplay_logloss"] == pytest.approx(-np.log(0.5))
    assert t.loc["3", "mae_minutes"] == pytest.approx(2.0) and t.loc["v0", "mae_minutes"] == pytest.approx(12.0)
    assert t.loc["3", "dev_pts"] == pytest.approx(2 * (2 * np.log(2) - 1))
    assert t.loc["diff", "mae_minutes"] == pytest.approx(-10.0)


# ---------------------------------------------------------------------------------------------- the reader

NOW = dt.datetime(2026, 12, 18, 15, 0, tzinfo=dt.timezone.utc)


def table_rows():
    rows = []
    for day, pts in ((dt.date(2026, 12, 18), 20.0), (dt.date(2026, 12, 20), 25.0)):
        rows.append({"espn_player_id": 11, "nba_player_id": 1, "player_name": "A", "game_date": day, "team": "AAA",
                     "opponent": "BBB", "p_play": 0.9, "minutes": 30.0, **{s: 1.0 for s in PR.STATS}, "pts": pts})
    return pd.DataFrame(rows)


def reader(scored_at, rows=None, fail=False):
    seen = []

    def read(sql):
        seen.append(sql)
        if fail:
            raise RuntimeError("relation ml.player_projections does not exist")
        if "max(scored_at)" in sql:
            return pd.DataFrame({"model_version": ["3"], "scored_at": [scored_at]}) if scored_at else pd.DataFrame()
        return table_rows() if rows is None else rows
    return read, seen


def test_load_serves_the_newest_model_and_maps_espn_ids():
    read, seen = reader(pd.Timestamp("2026-12-18T10:00:00Z"))
    proj, note = PR.load(NOW, read)
    assert proj.version == "3" and "fbb-projection v3" in note
    assert "ref.player_xwalk" in seen[1] and "model_version = '3'" in seen[1]
    assert proj.get(11, dt.date(2026, 12, 18))["pts"] == 20.0
    assert proj.get(11, dt.date(2026, 12, 19))["pts"] == 25.0         # no game that day: his next one
    assert proj.get(99, dt.date(2026, 12, 18)) is None


@pytest.mark.parametrize("scored_at,fail,reason", [
    (pd.Timestamp("2026-12-16T12:00:00Z"), False, "stale"),
    (None, False, "empty"),
    (None, True, "unavailable"),
])
def test_load_falls_back_when_missing_empty_or_stale(scored_at, fail, reason):
    read, _ = reader(scored_at, fail=fail)
    proj, note = PR.load(NOW, read)
    assert proj is None and reason in note


def test_injury_tags_map_the_models_p_play_today_and_later():
    """combine_p_play: ACTIVE is calibrated on p and projected minutes, higher today (the tag's day) than later; OUT is
    0 today and small later; DAY_TO_DAY keeps min(p, its chance) on both; SUSPENSION / INJURY_RESERVE are 0 on both."""
    from fbb.league import PLAY_PROB
    days = lambda p, tag, m: PR.p_play_days(p, tag, PLAY_PROB, 1.0, minutes=m)   # noqa: E731
    gordon = days(0.34, "ACTIVE", 30)          # a rotation player the model has low after injuries
    bench = days(0.34, "ACTIVE", 8)            # a deep-bench player at the same P (DNP-CDs)
    starter = days(0.95, "ACTIVE", 32)
    assert gordon == pytest.approx((0.814, 0.688), abs=0.002)
    assert bench == pytest.approx((0.327, 0.196), abs=0.002)
    assert starter == pytest.approx((0.965, 0.932), abs=0.002)
    assert gordon[0] > gordon[1] > 0.34 > bench[0] > bench[1]          # the rotation player rises, the bench doesn't
    assert days(0.6, "DAY_TO_DAY", 28) == (0.6, 0.6) and days(0.9, "DAY_TO_DAY", 28) == (0.65, 0.65)
    out = days(0.5, "OUT", 30)
    assert out[0] == 0.0 and out[1] == pytest.approx(0.196, abs=0.002)
    assert days(0.05, "OUT", 30)[1] < out[1] < days(0.9, "OUT", 30)[1] < 0.4    # long injuries stay low later too
    for tag in ("SUSPENSION", "INJURY_RESERVE"):
        assert days(0.9, tag, 30) == (0.0, 0.0)
    assert days(0.34, None, 30) == days(0.34, "NORMAL", 30) == gordon         # no tag counts as ACTIVE
    assert days(0.34, "ACTIVE", None) == days(0.34, "ACTIVE", float("nan")) == (0.34, 0.34)   # no minutes: as is
    assert days(0.8, "SOME_NEW_TAG", 30) == (0.8, 0.8)                         # a tag not in the table: `default`
    assert PR.combine_p_play(0.9, "DAY_TO_DAY", {"DAY_TO_DAY": 0.6}, 0.0, minutes=30, same_day=True) == 0.6


def test_active_mapping_is_monotone_in_p_and_higher_on_the_tags_day():
    p = np.linspace(0.001, 0.999, 500)
    for m in (0, 5, 12, 20, 30, 36, 40, 48):                  # 48: above the cap, treated as 40
        today, later = PR.p_active(p, m, True), PR.p_active(p, m, False)
        assert (np.diff(today) > 0).all() and (np.diff(later) > 0).all() and (today > later).all()
    assert (np.diff(PR.p_out_later(p)) > 0).all()
    c = PR.ACTIVE_COEF
    assert c["logit_p"] + PR.MINUTES_CAP / 10 * c["logit_p_x_minutes"] > 0    # what keeps it monotone in p
    assert PR.active_terms([0.5, 0.9], 50, [True, False]).shape == (2, len(PR.ACTIVE_TERMS))


def test_write_refuses_to_overwrite_served_history(nba, monkeypatch):
    import psycopg2.extras
    monkeypatch.setattr(psycopg2.extras, "execute_values", lambda *a, **k: pytest.fail("inserted"))
    pg, ps, pos, sched = nba
    out = S.finish(rows_for(pg, ps, pos, sched, days=2), "3", "run123", "2026-12-18T12:00:00Z")
    day = ASOF.date()
    for today, newest in ((day + dt.timedelta(days=1), None), (day, day + dt.timedelta(days=2))):
        conn = FakeConn(newest)
        with pytest.raises(S.PastAsOf):
            S.write(out, conn, ASOF, today=today)
        assert "DELETE" not in [x[0] for x in conn.log] and not conn.committed   # rolled back, nothing deleted
    S.check_asof(day, day, day)                                    # re-scoring today is fine


def test_v0_is_best_effort(nba, capsys):
    def broken(_):
        raise FileNotFoundError("features_v7.parquet is missing")
    assert S.v0_or_none(make=broken) is None and "v0 rows skipped" in capsys.readouterr().out
    pg, ps, pos, sched = nba
    rows = S.projection_rows(pg, ps, pos, T.SEASON, ASOF, 3, sched, fake_model, None, T.CONF)
    assert set(rows["arm"]) == {"model"} and len(rows)
    assert set(S.finish(rows, "3", "r", "2026-12-18T12:00Z")["model_version"]) == {"3"}


def test_a_day_past_the_last_projected_game_is_missing():
    read, _ = reader(pd.Timestamp("2026-12-18T10:00:00Z"))
    proj, _ = PR.load(NOW, read)
    assert proj.get(11, dt.date(2026, 12, 21)) is None              # last row is Dec 20: no old row returned
    assert proj.get(11)["pts"] == 20.0                               # no day: his first row


def test_load_falls_back_when_the_rows_read_fails():
    calls = []

    def read(sql):
        calls.append(sql)
        if "max(scored_at)" in sql:
            return pd.DataFrame({"model_version": ["3"], "scored_at": [pd.Timestamp("2026-12-18T10:00:00Z")]})
        raise ConnectionError("network down")
    proj, note = PR.load(NOW, read)
    assert proj is None and "rows unavailable (ConnectionError)" in note and len(calls) == 2


def test_validate_warns_when_the_projections_table_is_missing(monkeypatch, capsys):
    from fbb import validate as V

    class Cur:
        def execute(self, sql, params=None):
            assert "ml.player_projections" not in sql or "to_regclass" in sql, "queried a missing table"

        def fetchone(self):
            return (None,)                                           # to_regclass: no such table

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class Conn(Cur):
        def cursor(self):
            return Cur()
    monkeypatch.setattr(V, "get_conn", lambda: Conn())
    assert V.run("ml.player_projections") is True                   # warn-level: the refresh still passes
    out = capsys.readouterr().out
    assert out.count("ml.player_projections does not exist") == 2 and "warn" in out
