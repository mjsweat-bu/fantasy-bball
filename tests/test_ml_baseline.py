"""fbb.ml.baseline (v0): same line as daily_lineup.per_game_line, as-of inputs, prior seasons, P(plays).

Uses the synthetic league from test_ml_features (two seasons, three teams)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fbb.ml import baseline as B
from fbb.ml import evaluate as E
from fbb.ml import features as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import daily_lineup as dl  # noqa: E402
import test_ml_features as T  # noqa: E402

ESPN_ID = {"pts": dl.PTS, "reb": dl.REB, "ast": dl.AST, "stl": dl.STL, "blk": dl.BLK, "tov": dl.TO,
           "fg3m": dl.TPM, "fgm": dl.FGM, "fga": dl.FGA, "ftm": dl.FTM, "fta": dl.FTA}


@pytest.fixture(scope="module")
def built():
    return F.build(T.make_player_games(), T.make_player_seasons(), T.make_positions(), T.CONF)


@pytest.fixture(scope="module")
def x(built):
    return B.inputs(built, T.make_player_seasons())


def test_weights_match_daily_lineup():
    assert dict((p, (w, g)) for p, w, g in dl.BLEND) == {
        "00": (B.SEASON_W, B.SEASON_FULL), "02": (B.RECENT_W, B.RECENT_FULL), "10": (B.PROJ_W, 0)}
    assert dl.PRIOR_SEASON_WEIGHT == B.PRIOR_W
    assert B.STATS[0] == "minutes" and set(ESPN_ID) == set(B.STATS) - {"minutes"}


def _espn(line, gp, prefix, season=2027):
    avg = {str(ESPN_ID[s]): v for s, v in line.items()}
    return {"id": f"{prefix}{season}", "averageStats": avg, "stats": {"42": gp}}


def _row(szn_gp, szn, l15_gp, l15, prior_gp, prior):
    r = {"szn_gp": szn_gp, "l15_gp": l15_gp, "prior_gp": prior_gp, "play_k": 0, "play_n": 0, "miss_streak": 0}
    for s in B.STATS:
        r[f"szn_{s}"] = szn.get(s, 0) * szn_gp
        r[f"l15_{s}"] = l15.get(s, 0) * l15_gp
        r[f"prior_{s}"] = prior.get(s, np.nan) if prior_gp else np.nan
    return r


@pytest.mark.parametrize("szn_gp,l15_gp,has_prior", [(20, 7, True), (8, 4, True), (3, 3, True), (2, 2, False),
                                                     (0, 0, True), (10, 0, True)])
@pytest.mark.parametrize("projection", ["none", "prior"])
def test_line_equals_per_game_line(szn_gp, l15_gp, has_prior, projection):
    """Same numbers as daily_lineup.per_game_line on ESPN splits holding the same averages. 'none' = no "10"
    split; 'prior' = last season's averages in the "10" split."""
    rng = np.random.default_rng(szn_gp * 10 + l15_gp)
    szn, l15, prior = ({s: float(rng.uniform(0.5, 20)) for s in ESPN_ID} for _ in range(3))
    splits = [_espn(szn, szn_gp, "00"), _espn(l15, l15_gp, "02")]
    if has_prior:
        splits.append(_espn(prior, 60, "00", 2026))
        if projection == "prior":
            splits.append(_espn(prior, 0, "10"))
    want = dl.per_game_line(splits, 2027)
    x = pd.DataFrame([_row(szn_gp, szn, l15_gp, l15, 60 if has_prior else 0, prior)])
    got = B.V0(projection=projection).line(x).iloc[0]
    if want is None:
        assert (got[list(ESPN_ID)] == 0).all()                 # empty fallback in this bare V0
        return
    for s, sid in ESPN_ID.items():
        assert got[s] == pytest.approx(want[sid]), s


def test_no_term_gets_the_fallback_line():
    x = pd.DataFrame([_row(0, {}, 0, {}, 0, {})])
    v0 = B.V0(fallback={s: 1.5 for s in B.STATS})
    assert (v0.line(x).iloc[0] == 1.5).all()


def test_inputs_are_as_of_before_tipoff(built, x):
    """Season and last-15-day totals equal brute-force sums over strictly earlier games of the player-season."""
    df = built.assign(game_date=pd.to_datetime(built.game_date))
    rng = np.random.default_rng(1)
    for i in rng.choice(len(df), 60, replace=False):
        r = df.loc[i]
        same = df[(df.nba_player_id == r.nba_player_id) & (df.season == r.season)]
        before = same[same.game_date < r.game_date]
        recent = before[before.game_date >= r.game_date - pd.Timedelta(days=B.RECENT_DAYS)]
        assert x.loc[i, "szn_gp"] == before.played.sum()
        assert x.loc[i, "l15_gp"] == recent.played.sum()
        for s in ("minutes", "pts", "fga"):
            assert x.loc[i, f"szn_{s}"] == pytest.approx(before[s].sum())
            assert x.loc[i, f"l15_{s}"] == pytest.approx(recent[s].sum())
        last = before.tail(B.PLAY_WINDOW)
        assert (x.loc[i, "play_n"], x.loc[i, "play_k"]) == (len(last), last.played.sum())
        if len(before) == 0:
            assert np.isnan(x.loc[i, "miss_streak"])
        else:
            played = before.played.to_numpy()
            streak = len(played) - (np.flatnonzero(played == 1).max() + 1 if played.any() else 0)
            assert x.loc[i, "miss_streak"] == streak == r.missed_streak


def test_inputs_agree_with_features(built, x):
    played = built.min_szn.notna()
    assert (x.szn_gp == built.games_played_szn).all()
    assert np.allclose((x.szn_minutes / x.szn_gp)[played], built.min_szn[played])


def test_no_peeking_at_the_game_itself():
    target = f"{T.SEASON}g015"
    pg = T.make_player_games()
    a = F.build(pg, T.make_player_seasons(), T.make_positions(), T.CONF)
    hit = pg.game_id == target
    for col in ["pts", "reb", "ast", "fgm", "fga", "ftm", "fta"]:
        pg.loc[hit, col] = pg.loc[hit, col] * 3 + 1
    b = F.build(pg, T.make_player_seasons(), T.make_positions(), T.CONF)
    xa, xb = B.inputs(a, T.make_player_seasons()), B.inputs(b, T.make_player_seasons())
    date = a.loc[a.game_id == target, "game_date"].iloc[0]
    upto = (a.game_date <= date).to_numpy()
    pd.testing.assert_frame_equal(xa[upto], xb[upto])
    assert not xa.loc[~upto, "szn_pts"].equals(xb.loc[~upto, "szn_pts"])


def test_blank_labels_of_unplayed_rows_stay_local(built, x):
    """Serving: tonight's row has no box score yet. It must not blank anyone's inputs."""
    tonight = built.copy()
    last = tonight.groupby("nba_player_id").game_date.transform("max") == tonight.game_date
    i = tonight[last & (tonight.season == T.SEASON)].index[0]
    tonight.loc[i, F.LABELS] = np.nan
    got = B.inputs(tonight, T.make_player_seasons())
    pd.testing.assert_frame_equal(got.drop(index=i), x.drop(index=i))
    pd.testing.assert_series_equal(got.loc[i], x.loc[i])


def test_prior_season_from_box_scores_then_file(built, x):
    """2025 rows: last season from 2024's box scores (all teams). 2024 rows: the file's 2023 line.
    The file's 2025 line (PTS 99) is never read."""
    p = built[(built.season == T.SEASON) & (built.nba_player_id == T.TRADED)].index[0]
    prev = built[(built.season == T.PREV) & (built.nba_player_id == T.TRADED) & (built.played == 1)]
    assert x.loc[p, "prior_gp"] == len(prev)
    assert x.loc[p, "prior_pts"] == pytest.approx(prev.pts.mean())
    q = built[built.season == T.PREV].index
    assert (x.loc[q, "prior_pts"].dropna() == 10.0).all() and (x.loc[q, "prior_gp"].dropna() == 60).all()
    assert not (x["prior_pts"] == 99.0).any()
    assert x.loc[built.nba_player_id == 32, "prior_gp"].loc[built.season == T.PREV].isna().all()


def test_p_play_lookup():
    x = pd.DataFrame({"miss_streak": [np.nan, 0, 1, 4, 30], "play_k": 0, "play_n": 0})
    v0 = B.V0(base_rate=0.7, lookups={"prev": {-1: 0.6, 0: 0.9, 1: 0.3},
                                       "streak": {-1: 0.6, 0: 0.9, 1: 0.5, 4: 0.2, 10: 0.05}})
    assert v0.p_play(x, "prev").tolist() == pytest.approx([0.6, 0.9, 0.3, 0.3, 0.3])
    assert v0.p_play(x, "streak").tolist() == pytest.approx([0.6, 0.9, 0.5, 0.2, 0.05])
    with pytest.raises(ValueError):
        v0.p_play(x, "tags")


def test_p_play_shrinks_toward_base_rate():
    x = pd.DataFrame({"play_k": [0, 10, 5, 0], "play_n": [0, 10, 10, 3], "miss_streak": np.nan})
    p = B.V0(shrink=2.0, base_rate=0.8).p_play(x)
    assert p.tolist() == pytest.approx([0.8, 11.6 / 12, 6.6 / 12, 1.6 / 5])


def test_fit_uses_only_the_rows_given(built, x):
    tr = built.season == T.PREV
    v0 = B.V0().fit(built[tr], x[tr])
    pop = E.p_play_rows(built[tr])
    assert v0.base_rate == pytest.approx(built.loc[tr][pop].played.mean())
    assert v0.shrink in B.SHRINK_GRID
    assert set(v0.lookups) == {"prev", "streak"} and set(v0.lookups["prev"]) <= {-1, 0, 1}
    assert max(v0.lookups["streak"]) <= B.STREAK_CAP
    for method in B.P_PLAY_METHODS:
        assert v0.p_play(x, method).between(0, 1).all()
    pred = v0.predict(x)
    assert list(pred.columns) == ["p_play"] + B.STATS
    assert pred.notna().all().all() and pred["p_play"].between(0, 1).all()


def test_fit_shrink_ignores_the_chosen_method(built, x):
    tr = built.season == T.PREV
    assert B.V0(p_play_method="streak").fit(built[tr], x[tr]).shrink == B.V0().fit(built[tr], x[tr]).shrink


def test_build_bar_pick_needs_no_bootstrap(built, x):
    """fbb.ml.models rebuilds the bar with boot=0: the picks read only means, so they match the logged bar's."""
    df = built.assign(split=np.where(built.season == T.PREV, "train", "valid"))
    *_, quick = B.build_bar(df, x, splits=("valid",), boot=0)
    _, reports, choice, full = B.build_bar(df, x, splits=("train", "valid"), boot=20)
    assert quick.pick == full.pick and set(reports["none"]) == {"train", "valid"}
    assert set(choice["method"]) == set(B.P_PLAY_METHODS)
    pd.testing.assert_frame_equal(quick.predict(x), full.predict(x))


def test_bar_takes_each_stat_from_the_better_version(built, x):
    tr = built.season == T.PREV
    v = {p: B.V0(projection=p).fit(built[tr], x[tr]) for p in B.PROJECTIONS}
    table = lambda better: pd.DataFrame(
        [{"slice": "headline", "metric": m, "mean": (1.0 if better else 2.0)}
         for m in ["mae_minutes"] + [f"ev_dev_{s}" for s in B.STATS if s != "minutes"]])
    reports = {"none": {"valid": {"table": table(True)}}, "prior": {"valid": {"table": table(False)}}}
    tp = reports["prior"]["valid"]["table"]
    tp.loc[tp.metric.isin(["ev_dev_blk", "ev_dev_fga"]), "mean"] = 0.5
    tp.loc[tp.metric == "ev_dev_fgm", "mean"] = 1.2
    bar = B.V0Bar.from_reports(v, reports)
    assert bar.pick["blk"] == "prior" and bar.pick["pts"] == "none"
    assert bar.pick["fga"] == bar.pick["fgm"] == "prior"            # relative to the best: prior 1.2 + 1, none 1 + 2
    got = bar.predict(x)
    assert got["blk"].equals(v["prior"].predict(x)["blk"]) and got["pts"].equals(v["none"].predict(x)["pts"])


def test_pyfunc_round_trip(tmp_path, built, x):
    mlflow = pytest.importorskip("mlflow")
    from fbb.ml.pyfunc import V0PyFunc, pip_requirements

    v0 = B.V0(projection="prior").fit(built, x)
    mlflow.pyfunc.save_model(str(tmp_path / "v0"), python_model=V0PyFunc(v0),
                               pip_requirements=pip_requirements())
    loaded = mlflow.pyfunc.load_model(str(tmp_path / "v0"))
    pd.testing.assert_frame_equal(loaded.predict(x), v0.predict(x))


def test_streak_inputs_from_features_match_v0(built, x):
    """The models' P(plays) fallback reads v0's miss_streak off the feature row: same values on a real build, and the
    same lookup V0.fit sets."""
    got = B.streak_inputs(built)["miss_streak"]
    pd.testing.assert_series_equal(got, x["miss_streak"], check_names=False)
    tr = built["season"] == T.SEASON
    pop = E.p_play_rows(built[tr])
    v0 = B.V0(p_play_method="streak").fit(built[tr], x[tr])
    base, lookup = B.streak_lookup(built.loc[tr][pop]["played"], got[tr][pop])
    assert base == pytest.approx(v0.base_rate) and lookup == pytest.approx(v0.lookups["streak"])


def test_baseline_cli_has_no_test_season_option():
    from fbb.ml import baseline as BL
    with pytest.raises(SystemExit):
        BL.main(["--include-test"])                    # the test season is read only by models final-test
