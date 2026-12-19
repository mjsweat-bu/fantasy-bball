"""fbb.ml.models: the composite HGB model and the ablation runner, on made-up feature rows."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")    # not in the slim cloud install (requirements-analysis.txt)

from fbb.ml import evaluate as E  # noqa: E402
from fbb.ml import features as F  # noqa: E402
from fbb.ml import models as M  # noqa: E402

# quick fits: the shape of the code path is what's under test. One OpenMP thread is set in conftest.py.
SMALL = {"max_iter": 5, "max_leaf_nodes": 7}


def make_features(n_players=30, n_games=30, seed=0, extra_rows=0):
    """A feature table with every column: two training seasons and a validation season."""
    rng = np.random.default_rng(seed)
    rows = []
    for season, split in ((2023, "train"), (2024, "train"), (2025, "valid")):
        dates = pd.date_range(f"{season - 1}-10-25", periods=n_games, freq="2D")
        for p in range(n_players + (extra_rows if split == "valid" else 0)):
            for g in range(n_games):
                rows.append({"season": season, "split": split, "game_id": f"{season}{g:03d}{p % 30:02d}",
                             "game_date": dates[g], "team": f"T{p % 30}", "opponent": "X", "nba_player_id": p,
                             "espn_player_id": p, "player_name": f"p{p}", "stint_game_no": g + 1, "extended": 0,
                             "head_eligible": float(p % 3 == 0)})
    df = pd.DataFrame(rows)
    n = len(df)
    for c in F.FEATURE_COLUMNS:
        df[c] = rng.normal(size=n)
    df["min_ewm"] = rng.uniform(5, 36, n)
    df["fg_pct_shrunk"] = np.where(rng.random(n) < 0.1, np.nan, rng.uniform(0.4, 0.55, n))
    df["ft_pct_shrunk"] = rng.uniform(0.6, 0.9, n)
    df["missed_streak"] = rng.choice([0, 0, 0, 1, 5], n)
    df["eliminated"] = (rng.random(n) < 0.05).astype(float)
    df["clinched_top6"] = 0.0
    df["out_min_prev"] = np.where(rng.random(n) < 0.3, 20.0, 0.0)
    p_play = 1 / (1 + np.exp(-(1.5 - 0.6 * df["missed_streak"])))
    df["played"] = (rng.random(n) < p_play).astype(int)
    mins = np.clip(df["min_ewm"] + rng.normal(0, 4, n), 1, 48)
    df["minutes"] = np.where(df["played"] == 1, mins, 0.0)
    for s, rate in {"pts": .5, "reb": .2, "ast": .12, "stl": .03, "blk": .02, "tov": .05, "fg3m": .06,
                    "fga": .4, "fta": .12}.items():
        df[s] = np.where(df["played"] == 1, rng.poisson(rate * mins), 0)
    df["fgm"] = rng.binomial(df["fga"], 0.47)
    df["ftm"] = rng.binomial(df["fta"], 0.78)
    return F.add_make_history(df)                    # make% inputs, as features.build adds them (v6)


@pytest.fixture(scope="module")
def df():
    return make_features()


@pytest.fixture(scope="module")
def fitted(df):
    return M.fit_arm(df, hgb=SMALL)


def test_feature_list_drops_groups():
    full = M.feature_list()
    assert full == F.FEATURE_COLUMNS
    no_race = M.feature_list(("race",))
    assert set(full) - set(no_race) == set(F.FEATURES["race"])
    with pytest.raises(ValueError):
        M.feature_list(("nope",))


def test_predict_shape_and_ranges(df, fitted):
    model, scored = fitted
    assert (scored["split"] == "valid").all()
    pred = scored[[f"pred_{c}" for c in M.OUTPUTS]]
    assert pred.notna().all().all()
    assert pred["pred_p_play"].between(0, 1).all()
    assert pred["pred_minutes"].between(0, 48).all()
    assert (pred.drop(columns="pred_p_play") >= 0).all().all()
    # a full set of predictions: every metric evaluate() knows, so compare() can score it
    metrics = set(E.losses(scored))
    assert {"pplay_logloss", "mae_minutes", "wse_fg_pct"} | {f"ev_dev_{s}" for s in E.COUNT_STATS} <= metrics


def test_makes_are_attempts_times_make_pct(df, fitted):
    model, s = fitted
    assert model.make_methods() == {"fgm": "betabin", "ftm": "betabin"}          # the default (makes study)
    for mk, (att, *_) in M.MAKES.items():
        np.testing.assert_allclose(s[f"pred_{mk}"], s[f"pred_{att}"] * model.make_pct_pred(s, mk))
    _, s = M.reuse_arm(model, df, make_pct="shrunk")
    np.testing.assert_allclose(s["pred_fgm"], s["pred_fga"] * s["fg_pct_shrunk"].fillna(F.LEAGUE_FG))
    np.testing.assert_allclose(s["pred_ftm"], s["pred_fta"] * s["ft_pct_shrunk"])


def test_p_play_never_reads_same_day_features(df, fitted):
    model, _ = fitted
    assert not set(F.SAME_DAY_FEATURES) & set(model.p_play_features)
    assert F.SAME_DAY_FEATURES == [] and model.p_play_features == model.features     # v7: none left to drop


def test_biased_first_rows_get_v0_streak_p_play(df, fitted):
    """A stint's first row that isn't head-eligible (debut, trade) is outside P(plays)'s rows: v0's streak lookup,
    fit on the same training rows, answers instead; every other row keeps the classifier's answer."""
    from fbb.ml import baseline as B

    model, _ = fitted
    v = df[df["split"] == "valid"]
    fb = E.biased_first_rows(v)
    assert fb.any() and (~fb).any()
    assert ((v["stint_game_no"] == 1) & (v["head_eligible"] == 1) & ~fb).any()     # head-eligible first rows stay
    tr = df[df["split"] == "train"]
    x = B.inputs(tr).assign(miss_streak=B.streak_inputs(tr)["miss_streak"])   # (made-up streaks; a real build's
    v0 = B.V0(p_play_method="streak").fit(tr, x)                               # agree: test_ml_baseline)
    got = model.predict(v)["p_play"]
    want = v0.p_play(B.streak_inputs(v))
    np.testing.assert_allclose(got[fb], want[fb])
    raw = M.Composite(model.features, hgb=SMALL, p_play_fallback="none")
    raw.binner, raw.models = model.binner, {k: m for k, m in model.models.items() if k != "p_play_fallback"}
    np.testing.assert_array_equal(got[~fb], raw.predict(v)["p_play"][~fb])
    assert not np.allclose(got[fb], raw.predict(v)["p_play"][fb])
    with pytest.raises(KeyError):
        model.predict(v.drop(columns=["head_eligible", "stint_game_no"]))


def test_fit_reads_training_rows_only(df, fitted):
    a, _ = fitted                                   # fit_arm(df, hgb=SMALL)
    noisy = df.copy()
    v = noisy["split"] == "valid"
    noisy.loc[v, "pts"] = 999                       # valid labels can't reach the fit
    noisy.loc[v, "played"] = 1 - noisy.loc[v, "played"]
    noisy.loc[v, "min_ewm"] += 100                  # nor valid features (the Binner's cut points)
    noisy.loc[v, "usage_l10"] *= 50
    b, _ = M.fit_arm(noisy, hgb=SMALL)
    assert not np.array_equal(a.binner.cuts["min_ewm"], M.Binner().fit(noisy[M.feature_list()]).cuts["min_ewm"])
    np.testing.assert_array_equal(a.binner.cuts["min_ewm"], b.binner.cuts["min_ewm"])
    x = df[df["split"] == "valid"]
    pd.testing.assert_frame_equal(a.predict(x), b.predict(x))


def _grouped(est, x, y, fit, val, w=None):
    """By hand, what Composite does with stopping "grouped": fit on the `fit` rows, early-stop on the `val` rows."""
    y = np.asarray(y)
    return est.fit(x[fit], y[fit], sample_weight=None if w is None else w[fit],
                   X_val=x[val], y_val=y[val], sample_weight_val=None if w is None else w[val])


def _refit(est, x, y, rows, val, w=None, mult=M.REFIT_MULT):
    """By hand, what Composite does with stopping "refit" on `rows`: early-stop a copy on the held-out players' rows
    (rows & val, fit on rows & ~val), then fit est on every row of `rows` at ceil(mult x n_iter), no stopping."""
    from sklearn.base import clone

    stop = _grouped(clone(est).set_params(early_stopping=True), x, y, rows & ~val, rows & val, w)
    est.set_params(early_stopping=False, max_iter=M.fixed_n_iter(stop.n_iter_, mult))
    return est.fit(x[rows], np.asarray(y)[rows], sample_weight=None if w is None else w[rows])


def test_fit_is_seeded(df):
    """Grouped early stopping holds out players drawn with the seed: the same seed gives the same players and fit."""
    x = df[df["split"] == "valid"]
    a, _ = M.fit_arm(df, hgb=SMALL)
    b, _ = M.fit_arm(df, hgb=SMALL)
    assert a.stopping == "refit" and a.refit_mult == M.REFIT_MULT == 1.1   # the default
    np.testing.assert_array_equal(a.val_players, b.val_players)
    pd.testing.assert_frame_equal(a.predict(x), b.predict(x))
    assert a.fit_info == b.fit_info
    train = df[df["split"] == "train"]
    c = M.Composite(M.feature_list(), hgb=SMALL, seed=1).fit(train)
    assert set(a.val_players) != set(c.val_players)
    # grouped stopping leaves the held-out players out, so the seed changes the fit; a refit of all rows at the cap
    # (SMALL stops at max_iter 5 under either draw) does not
    g0, g1 = (M.Composite(M.feature_list(), hgb=SMALL, stopping="grouped", seed=k).fit(train) for k in (0, 1))
    assert not np.allclose(g0.predict(x)["pts"], g1.predict(x)["pts"])


def test_holdout_players():
    p = np.repeat(np.arange(40) * 7, 5)                                  # 40 players, 5 rows each
    h = M.holdout_players(p, seed=3)
    assert len(h) == 4 and set(h) <= set(p) and (np.diff(h) > 0).all()
    np.testing.assert_array_equal(h, M.holdout_players(p[::-1], seed=3))    # row order doesn't matter
    assert not np.array_equal(h, M.holdout_players(p, seed=4))
    assert len(M.holdout_players([1, 2], seed=0)) == 1                    # at least one, never all
    with pytest.raises(ValueError, match="two players"):
        M.holdout_players([5, 5, 5], seed=0)


class _Spy:
    """Records every HGB fit: estimator, fit rows, early-stopping rows, weights."""

    def __init__(self, monkeypatch):
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

        self.calls = []
        for cls in (HistGradientBoostingClassifier, HistGradientBoostingRegressor):
            def spy(est, X, y, sample_weight=None, *, X_val=None, y_val=None, sample_weight_val=None,
                    _orig=cls.fit):
                self.calls.append({"est": est, "rows": X.index, "val_rows": None if X_val is None else X_val.index,
                                   "w": sample_weight is not None, "w_val": sample_weight_val is not None})
                return _orig(est, X, y, sample_weight, X_val=X_val, y_val=y_val, sample_weight_val=sample_weight_val)
            monkeypatch.setattr(cls, "fit", spy)


@pytest.mark.parametrize("opts, n_oof", [({"calibration": "isotonic", "minutes_dist": "quantile_cqr"}, 2 + 4),
                                         ({"minutes_dist": "residual"}, 2)])
def test_grouped_early_stopping_holds_out_whole_players(df, monkeypatch, opts, n_oof):
    """Every HGB fit (P(plays), minutes, quantiles, rates, the leave-one-season-out fits) early-stops on the rows of
    the held-out players only, and no HGB fits their rows: no player is on both sides."""
    train = df[df["split"] == "train"]
    spy = _Spy(monkeypatch)
    model = M.Composite(M.feature_list(), hgb=SMALL, stopping="grouped", **opts).fit(train)
    n_q = 3 if model.minutes_dist == "quantile_cqr" else 0
    assert len(spy.calls) == 2 + n_q + n_oof + len(F.RATE_STATS)       # p_play, minutes, quantiles, OOF, rates
    assert len(model.val_players) == round(M.ES_SHARE * train["nba_player_id"].nunique())
    player = train["nba_player_id"]
    for c in spy.calls:
        assert c["est"].early_stopping is True and c["val_rows"] is not None
        fit_p, val_p = set(player[c["rows"]]), set(player[c["val_rows"]])
        assert not fit_p & val_p
        assert val_p == set(model.val_players) and not fit_p & set(model.val_players)
        assert c["w"] == c["w_val"] == (c["est"].loss == "poisson")     # rate models: minutes weights on both sides
    n_iter = {k for k in model.fit_info if k.startswith("n_iter.")}
    assert len(n_iter) == len(spy.calls)                                # one n_iter_ per fit
    assert model.fit_info["stopping.val_players"] == len(model.val_players)


def test_stopping_modes(df, monkeypatch):
    train = df[df["split"] == "train"]
    spy = _Spy(monkeypatch)
    off = M.Composite(M.feature_list(), hgb=SMALL, stopping="off", minutes_dist="none").fit(train)
    assert all(c["est"].early_stopping is False and c["val_rows"] is None for c in spy.calls)
    assert off.val_players is None and all(v == SMALL["max_iter"] for k, v in off.fit_info.items()
                                           if k.startswith("n_iter."))
    assert off.params()["n_iter_at_max"] != "none" and off.params()["es_validation_group"] == "none"
    spy.calls.clear()
    auto = M.Composite(M.feature_list(), hgb={**SMALL, "validation_fraction": 0.2}, stopping="auto",
                       minutes_dist="none").fit(train)
    assert all(c["est"].early_stopping == "auto" and c["val_rows"] is None for c in spy.calls)
    assert auto.params()["early_stopping"].startswith("sklearn auto") and "0.2" in auto.params()["early_stopping"]
    for bad, match in [({"stopping": "early"}, "stopping must be"),
                       ({"hgb": {"early_stopping": True}}, "Composite.stopping"),
                       ({"hgb": {"validation_fraction": 0.2}}, "Composite.stopping")]:
        with pytest.raises(ValueError, match=match):
            M.Composite(M.feature_list(), **bad).fit(train)


def test_early_stopping_stops_and_n_iter_is_recorded(df):
    """With room to run, the held-out players stop the fits early; each fit's n_iter_ lands in fit_info and params."""
    train = df[df["split"] == "train"]
    hgb = {"max_iter": 300, "max_leaf_nodes": 7, "n_iter_no_change": 3}
    model = M.Composite(M.feature_list(), hgb=hgb, stopping="grouped", minutes_dist="none").fit(train)
    n_iter = {k[len("n_iter."):]: v for k, v in model.fit_info.items() if k.startswith("n_iter.")}
    assert set(n_iter) == {"p_play", "minutes", *F.RATE_STATS}
    assert n_iter["minutes"] == model.models["minutes"].n_iter_ < 300
    assert all(v < 300 for v in n_iter.values())
    p = model.params()
    assert p["es_validation_group"] == "nba_player_id" and p["es_max_iter"] == 300 and p["es_n_iter_no_change"] == 3
    assert p["early_stopping"].startswith("on: validation") and p["n_iter_at_max"] == "none"
    assert f"minutes {n_iter['minutes']}" in p["n_iter"] and "p_play" in p["n_iter"]
    # best iteration on the held-out players and the loss given back after it, per fit
    m = model.models["minutes"]
    best = model.fit_info["best_iter.minutes"]
    assert best == int(np.argmax(m.validation_score_)) and 0 < best < n_iter["minutes"]
    assert model.fit_info["loss_gap.minutes"] == pytest.approx(m.validation_score_[best] - m.validation_score_[-1])
    assert all(model.fit_info[f"loss_gap.{k}"] >= 0 for k in n_iter)
    assert all(model.fit_info[f"best_iter.{k}"] <= v for k, v in n_iter.items())
    assert f"minutes {best}" in p["best_iter"]
    assert p["es_val_players"] == len(model.val_players)
    assert p["es_val_players_sha"] == M.val_players_sha(model.val_players)


def test_fixed_n_iter():
    assert M.fixed_n_iter(50) == 55 and M.fixed_n_iter(81) == 90 and M.fixed_n_iter(40) == 44   # 1.1 x 50 is 55, not 56
    assert M.fixed_n_iter(1) == 2 and M.fixed_n_iter(10, 1.0) == 10 and M.fixed_n_iter(7, 1.5) == 11
    assert M.fixed_n_iter(0) == 1


@pytest.mark.parametrize("opts, n_oof", [({"calibration": "isotonic", "minutes_dist": "quantile_cqr"}, 2 + 4),
                                         ({"minutes_dist": "residual"}, 2)])
def test_refit_stops_on_held_out_players_then_refits_all_rows(df, monkeypatch, opts, n_oof):
    """stopping "refit": every HGB fit, the leave-one-season-out folds included, is a grouped early-stopping fit
    (held-out players only on the validation side) followed by a fit of the same rows plus the held-out players' at
    max_iter = ceil(1.1 x the stopped n_iter) with early stopping off; no validation-season row is ever seen."""
    spy = _Spy(monkeypatch)
    model, _ = M.fit_arm(df, hgb=SMALL, refit_mult=1.5, **opts)
    assert model.stopping == "refit"
    n_q = 3 if model.minutes_dist == "quantile_cqr" else 0
    n_models = 2 + n_q + n_oof + len(F.RATE_STATS)
    assert len(spy.calls) == 2 * n_models
    train_ids = df.index[df["split"] == "train"]
    player = df["nba_player_id"]
    held = set(model.val_players)
    stopped = {k[len("n_iter_stopped."):]: v for k, v in model.fit_info.items() if k.startswith("n_iter_stopped.")}
    final = {k[len("n_iter."):]: v for k, v in model.fit_info.items() if k.startswith("n_iter.")}
    assert len(stopped) == len(final) == n_models and set(stopped) == set(final)
    for (key, n_stop), stop, fit in zip(stopped.items(), spy.calls[::2], spy.calls[1::2]):
        assert stop["est"].early_stopping is True and set(player[stop["val_rows"]]) == held
        assert not set(player[stop["rows"]]) & held
        assert fit["est"].early_stopping is False and fit["val_rows"] is None
        assert fit["est"].max_iter == fit["est"].n_iter_ == M.fixed_n_iter(n_stop, 1.5) == final[key]
        assert stop["est"].n_iter_ == n_stop
        assert set(fit["rows"]) == set(stop["rows"]) | set(stop["val_rows"])     # the refit adds the held-out rows
        assert set(fit["rows"]) <= set(train_ids)                                # never a validation-season row
        assert fit["w"] == stop["w"] == stop["w_val"] == (fit["est"].loss == "poisson")
        if key.startswith("oof_"):                                              # fold: its own training seasons
            left_out = int(key.rsplit(".", 1)[1])
            assert left_out not in set(df.loc[fit["rows"], "season"])
    for k in ("p_play", "minutes", "pts"):                                       # the final models are the refits
        assert model.models[k].early_stopping is False and model.models[k].n_iter_ == final[k]
    p = model.params()
    assert p["refit_mult"] == 1.5 and p["early_stopping"].startswith("refit:") and "ceil(1.5" in p["early_stopping"]
    assert f"minutes {stopped['minutes']}" in p["n_iter_stopped"] and f"minutes {final['minutes']}" in p["n_iter"]
    assert p["es_validation_group"] == "nba_player_id"


def test_refit_matches_by_hand_and_picks_n_iter_from_training_rows_only(df):
    """With room to stop, the final minutes model equals a by-hand refit: grouped stop on the training seasons'
    held-out players, then all training rows at fixed_n_iter. Validation-season labels can't change n_iter."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    hgb = {"max_iter": 300, "max_leaf_nodes": 7, "n_iter_no_change": 3}
    model, _ = M.fit_arm(df, hgb=hgb, minutes_dist="none")
    assert model.fit_info["n_iter_stopped.minutes"] < 300 and model.params()["n_iter_at_max"] == "none"
    assert model.fit_info["n_iter.minutes"] == M.fixed_n_iter(model.fit_info["n_iter_stopped.minutes"])
    tr = df[(df["split"] == "train") & (df["played"] == 1)]
    x = model.binner.transform(tr[model.features])
    val = tr["nba_player_id"].isin(model.val_players).to_numpy()
    m = _refit(HistGradientBoostingRegressor(random_state=M.SEED, **hgb), x, tr["minutes"], np.ones(len(tr), bool), val)
    np.testing.assert_array_equal(model.models["minutes"].predict(x), m.predict(x))
    noisy = df.copy()
    v = noisy["split"] == "valid"
    noisy.loc[v, "minutes"] = np.where(noisy.loc[v, "played"] == 1, 47.0, 0.0)
    noisy.loc[v, "played"] = 1 - noisy.loc[v, "played"]
    other, _ = M.fit_arm(noisy, hgb=hgb, minutes_dist="none")
    assert other.fit_info == model.fit_info


def test_refit_settings_are_checked(df):
    train = df[df["split"] == "train"]
    for bad in (0.9, "1.1", None):
        with pytest.raises(ValueError, match="refit_mult must be"):
            M.Composite(M.feature_list(), hgb=SMALL, refit_mult=bad).fit(train)


def test_with_refit_mult():
    arms = {"a": ("f.parquet", ()), "g": ("f.parquet", (), {"stopping": "grouped"}),
            "r": ("f.parquet", ("race",), {"stopping": "refit", "minutes_dist": "none"})}
    assert M.with_refit_mult(arms, None) is arms
    got = M.with_refit_mult(arms, 1.3)
    assert got == {"a": ("f.parquet", (), {"refit_mult": 1.3}), "g": arms["g"],
                   "r": ("f.parquet", ("race",), {"stopping": "refit", "minutes_dist": "none", "refit_mult": 1.3})}


def test_val_players_sha():
    a = M.val_players_sha(np.array([30, 4, 17]))
    assert a == M.val_players_sha([4, 17, 30]) and len(a) == 64            # order doesn't matter
    assert a != M.val_players_sha([4, 17, 31]) and a != M.val_players_sha([4, 17])


def test_auto_stopping_is_plain_sklearn(df):
    """stopping="auto" fits as before the grouped holdout (commit 74d95ab): every row, sklearn's own early stopping;
    "off" logs no best iteration (no validation set) and no held-out players."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    train = df[df["split"] == "train"]
    model = M.Composite(M.feature_list(), hgb=SMALL, stopping="auto", minutes_dist="none").fit(train)
    played = train[train["played"] == 1]
    x = model.binner.transform(played[model.features])
    want = HistGradientBoostingRegressor(random_state=M.SEED, **SMALL).fit(x, played["minutes"]).predict(x)
    np.testing.assert_array_equal(model.models["minutes"].predict(x), want)
    assert model.val_players is None and "es_val_players_sha" not in model.params()
    assert not any(k.startswith("best_iter.") for k in model.fit_info)    # under 10k rows: auto doesn't stop


def test_with_stopping():
    arms = {"a": ("f.parquet", ()), "b": ("f.parquet", ("race",), {"minutes_dist": "none"})}
    assert M.with_stopping(arms, None) is arms
    got = M.with_stopping(arms, "auto")
    assert got == {"a": ("f.parquet", (), {"stopping": "auto"}),
                   "b": ("f.parquet", ("race",), {"minutes_dist": "none", "stopping": "auto"})}
    for mode in M.STOPPINGS:                                              # the stopping study sets its own per arm
        with pytest.raises(ValueError, match="can't be overridden"):
            M.with_stopping(M.STOP_ARMS, mode)
    with pytest.raises(ValueError, match="stopping must be"):
        M.with_stopping(arms, "early")


def test_main_passes_stopping(monkeypatch):
    calls = []
    monkeypatch.setattr(M, "ablate", lambda *a, **k: calls.append(k))
    M.main(["calibrate", "--stopping", "auto", "--no-log"])
    M.main(["minutes", "--no-log"])
    M.main(["stopping", "--no-log"])
    M.main(["refit", "--no-log", "--refit-mult", "1.2"])
    assert [c["stopping"] for c in calls] == ["auto", None, None, None]
    assert [c["study"] for c in calls] == ["calibrate", "minutes", "stopping", "refit"]
    assert [c["refit_mult"] for c in calls] == [None, None, None, 1.2]
    with pytest.raises(SystemExit):                                       # the stopping study compares the modes
        M.main(["stopping", "--stopping", "auto"])


def test_binner_matches_hgb_bins_and_keeps_nan():
    # _BinMapper is private sklearn API: if a version bump breaks this import, re-check that Binner still
    # bins as HGB does before changing the test
    from sklearn.ensemble._hist_gradient_boosting.binning import _BinMapper
    rng = np.random.default_rng(3)
    x = pd.DataFrame({"many": rng.normal(size=5000), "few": rng.integers(0, 7, 5000).astype(float)})
    x.loc[::17, "many"] = np.nan
    b = M.Binner().fit(x)
    hgb = _BinMapper(n_bins=M.MAX_BINS + 1, subsample=None).fit(x.to_numpy())
    for i, c in enumerate(x):
        np.testing.assert_allclose(b.cuts[c], hgb.bin_thresholds_[i])
    t = b.transform(x)
    assert t["many"].isna().sum() == x["many"].isna().sum()
    assert t.nunique().max() <= M.MAX_BINS
    # order kept: a larger value never lands in a lower bin
    v = x["many"].dropna()
    assert (np.diff(t.loc[v.sort_values().index, "many"]) >= 0).all()


def test_rate_model_uses_minutes_as_exposure(df):
    """Points per minute fall with minutes (a fixed part per game), and minutes are noise to the features. The
    exposure-weighted rate (sum pts / sum minutes) gets the totals right; an unweighted mean of pts / minutes
    overweights short nights and overshoots."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    rng = np.random.default_rng(5)
    train = df[df["split"] == "train"].copy()
    played = train["played"] == 1
    mins = rng.uniform(1, 40, len(train))
    train["minutes"] = np.where(played, mins, 0.0)
    train["pts"] = np.where(played, rng.poisson(0.3 * mins + 4), 0)
    model = M.Composite(M.feature_list(), hgb=SMALL).fit(train)
    p = train[played]
    ratio = model.predict(p)["pts"].sum() / p["pts"].sum()
    assert 0.95 < ratio < 1.05
    xb = model.binner.transform(p[model.features])
    unweighted = HistGradientBoostingRegressor(loss="poisson", random_state=0, **SMALL).fit(xb, p["pts"] / p["minutes"])
    assert (model.predict(p)["minutes"] * unweighted.predict(xb)).sum() / p["pts"].sum() > 1.2


def test_ablate_end_to_end(tmp_path, df):
    # a second build missing some non-headline (extended) rows, the way rot15 lacks some stint tails
    other = make_features(seed=1)
    other.loc[other.index[::50], "extended"] = 1
    other.to_parquet(tmp_path / M.REFERENCE, index=False)
    other[~((other["extended"] == 1) & (other.index % 100 == 0))].to_parquet(tmp_path / "alt.parquet", index=False)
    arms = {"full": (M.REFERENCE, ()), "alt": ("alt.parquet", ()), "no_race": (M.REFERENCE, ("race",)),
            "iso": (M.REFERENCE, (), {"calibration": "isotonic"})}       # a third element goes to Composite
    comps = [("alt", "alt vs full", "full", "alt"), ("race", "race with vs without", "no_race", "full"),
             ("iso", "iso vs raw", "full", "iso")]
    import unittest.mock as um
    with um.patch.object(M, "fit_arm", lambda d, drop=(), hgb=None, **opts: _fit_small(d, drop, **opts)):
        out = M.ablate(tmp_path, boot=20, log=False, arms=arms, comparisons=comps, save_dir=tmp_path / "out")
    (saved,) = (tmp_path / "out").iterdir()
    assert {f.name for f in saved.iterdir()} == {"summary.csv", "compare_alt.csv", "compare_race.csv",
                                                 "compare_iso.csv", "valid_slices_full.csv", "valid_slices_alt.csv",
                                                 "valid_slices_no_race.csv", "valid_slices_iso.csv",
                                                 "minutes_diagnostics.csv"}     # default minutes_dist "residual"
    assert out["fitted"]["iso"].calibration == "isotonic" and out["fitted"]["full"].calibration == "none"
    fig = M.reliability_figure(out["reports"])
    assert len(fig.axes[0].lines) == 1 + len(arms)                        # the diagonal + one line per arm
    t = out["table"]
    assert list(t["comparison"]) == ["alt vs full", "race with vs without", "iso vs raw"]
    assert t["score"].notna().all() and (t["lo"] <= t["score"]).all() and (t["score"] <= t["hi"]).all()
    assert out["results"]["alt vs full"].attrs["matched"] < out["results"]["race with vs without"].attrs["matched"]


def _fit_small(d, drop, **opts):
    model = M.Composite(M.feature_list(drop), hgb=SMALL, **opts).fit(d[d["split"] == "train"])
    valid = d[d["split"] == "valid"]
    return model, valid.join(model.predict(valid).add_prefix("pred_"))


# ---------------------------------------------------------------------------------------------- calibration

@pytest.fixture(scope="module")
def iso(df):
    return M.fit_arm(df, hgb=SMALL, calibration="isotonic")


def test_isotonic_changes_only_p_play(df, fitted, iso):
    a, b = fitted[0], iso[0]
    valid = df[df["split"] == "valid"]
    raw = b.predict(valid, calibrated=False)
    pd.testing.assert_frame_equal(raw, a.predict(valid))          # same seed: the same classifier and line
    cal = b.predict(valid)
    pd.testing.assert_frame_equal(cal.drop(columns="p_play"), raw.drop(columns="p_play"))
    assert cal["p_play"].between(M.P_CLIP, 1 - M.P_CLIP).all()
    assert not np.allclose(cal["p_play"], raw["p_play"])
    keep = ~E.biased_first_rows(valid).to_numpy()                       # (fallback rows: v0's lookup, both ways)
    order = np.argsort(raw["p_play"].to_numpy()[keep], kind="stable")
    assert (np.diff(cal["p_play"].to_numpy()[keep][order]) >= -1e-12).all()   # a non-decreasing map of the raw value
    assert a.params()["p_play_calibration"] == "none" and "isotonic" in b.params()["p_play_calibration"]


def test_isotonic_is_fit_on_out_of_fold_predictions(df, iso):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.isotonic import IsotonicRegression

    model = iso[0]
    tr = df[df["split"] == "train"]
    pop = E.p_play_rows(tr)
    x = model.binner.transform(tr[model.features]).loc[pop, model.p_play_features]
    y, season = tr.loc[pop, "played"].astype(int), tr.loc[pop, "season"]
    val = tr.loc[pop, "nba_player_id"].isin(model.val_players).to_numpy()
    oof = np.full(len(y), np.nan)
    for s in (2023, 2024):                                         # each season scored by a model fit on the other
        held = (season == s).to_numpy()
        m = _refit(HistGradientBoostingClassifier(random_state=M.SEED, **SMALL), x, y, ~held, val)
        oof[held] = m.predict_proba(x[held])[:, 1]
    grid = np.linspace(0, 1, 201)
    fitted_map = model.models["p_play_cal"].predict(grid)
    want = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof, y).predict(grid)
    np.testing.assert_allclose(fitted_map, want)
    in_sample = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(
        model.models["p_play"].predict_proba(x)[:, 1], y).predict(grid)
    assert not np.allclose(fitted_map, in_sample)                  # the final classifier's own fit isn't used


def test_calibration_settings_are_checked(df):
    with pytest.raises(ValueError, match="calibration must be"):
        M.Composite(M.feature_list(), calibration="platt").fit(df[df["split"] == "train"])
    one_season = df[(df["split"] == "train") & (df["season"] == 2023)]
    with pytest.raises(ValueError, match="two training seasons"):
        M.Composite(M.feature_list(), hgb=SMALL, calibration="isotonic").fit(one_season)


def test_studies():
    assert M.STUDIES["ablate"]["reference"] == "features_v4.parquet" and M.STUDIES["ablate"]["feature_version"] == 4
    assert M.STUDIES["calibrate"]["reference"] == f"features_v{F.FEATURE_VERSION}.parquet"
    assert M.STUDIES["calibrate"]["feature_version"] == F.FEATURE_VERSION
    for st in M.STUDIES.values():
        for key, _, a, b in st["comparisons"]:
            assert {a, b} <= set(st["arms"]) | {"v0_bar"}


# ---------------------------------------------------------------------------------------------- minutes distribution

@pytest.fixture(scope="module", params=["quantile", "residual", "quantile_cqr"])
def mdist(df, request):
    return M.fit_arm(df, hgb=SMALL, minutes_dist=request.param)


def test_minutes_dist_adds_sorted_quantiles_and_changes_nothing_else(df, fitted, mdist):
    model, scored = mdist
    valid = df[df["split"] == "valid"]
    pred = model.predict(valid)
    assert list(pred.columns) == M.OUTPUTS + M.MINUTES_QCOLS
    pd.testing.assert_frame_equal(pred[M.OUTPUTS], fitted[0].predict(valid)[M.OUTPUTS])   # the same line
    q = pred[M.MINUTES_QCOLS].to_numpy()
    assert (np.diff(q, axis=1) >= 0).all() and (q >= M.MIN_PLAYED).all() and (q <= M.MAX_MINUTES).all()
    assert (q[:, 2] - q[:, 0]).mean() > 1                                       # a real spread, not a point
    t = E.evaluate(scored, boot=0)["table"]
    assert {"pinball_minutes", "cover_minutes_80", "width_minutes_80"} <= set(t["metric"])
    assert model.params()["minutes_dist"].startswith(model.minutes_dist)
    assert model.fit_info["n_iter.minutes"] >= 1
    if model.minutes_dist != "residual":
        assert all(model.fit_info[f"n_iter.{k}"] >= 1 for k in M.MINUTES_QCOLS)


def test_residual_quantiles_come_from_out_of_fold_residuals(df, mdist):
    from sklearn.ensemble import HistGradientBoostingRegressor

    model = mdist[0]
    if model.minutes_dist != "residual":
        pytest.skip("residual arm only")
    tr = df[(df["split"] == "train") & (df["played"] == 1)]
    x = model.binner.transform(tr[model.features])
    val = tr["nba_player_id"].isin(model.val_players).to_numpy()
    oof = np.full(len(tr), np.nan)
    for s in (2023, 2024):
        held = (tr["season"] == s).to_numpy()
        m = _refit(HistGradientBoostingRegressor(random_state=M.SEED, **SMALL), x, tr["minutes"], ~held, val)
        oof[held] = np.clip(m.predict(x[held]), 0, M.MAX_MINUTES)
    r = model.models["minutes_resid"]
    b = np.searchsorted(r["edges"], oof, side="right")
    resid = tr["minutes"].to_numpy() - oof
    levels = list(M.MINUTES_Q.values())
    counts = np.bincount(b, minlength=len(r["table"]))
    for i, n in enumerate(counts):                                # small bins fall back to the pooled quantiles
        want = np.quantile(resid[b == i], levels) if n >= M.MIN_BIN_ROWS else np.quantile(resid, levels)
        np.testing.assert_allclose(r["table"][i], want)
    assert (counts >= M.MIN_BIN_ROWS).any()
    assert len(r["table"]) == len(r["edges"]) + 1 <= M.RESID_BINS


def test_minutes_dist_settings_are_checked(df):
    with pytest.raises(ValueError, match="minutes_dist must be"):
        M.Composite(M.feature_list(), minutes_dist="gamma").fit(df[df["split"] == "train"])
    one_season = df[(df["split"] == "train") & (df["season"] == 2023)]
    for dist in ("residual", "quantile_cqr"):
        with pytest.raises(ValueError, match="two training seasons"):
            M.Composite(M.feature_list(), hgb=SMALL, minutes_dist=dist).fit(one_season)


def _report(cover, below, above):
    rows = [("headline", "cover_minutes_80", cover), ("headline", "below_minutes_p10", below),
            ("headline", "above_minutes_p90", above)]
    return {"table": pd.DataFrame(rows, columns=["slice", "metric", "mean"])}


OK, BAD = (0.80, 0.10, 0.10), (0.85, 0.075, 0.075)
WIN, TIE = (-0.1, -0.01), (-0.1, 0.01)       # pinball diff vs residual and its CI upper bound


@pytest.mark.parametrize("q, q_cov, c, c_cov, r_cov, want", [
    (WIN, OK, WIN, OK, OK, "quantile"),
    (TIE, OK, WIN, OK, OK, "quantile_cqr"),                       # quantile's CI touches 0
    (WIN, BAD, WIN, OK, OK, "quantile_cqr"),                      # quantile wins pinball but misses coverage
    (WIN, (0.80, 0.06, 0.14), TIE, OK, (0.79, 0.11, 0.10), "residual"),   # a tail out of range; cqr ties
    (WIN, BAD, WIN, BAD, (0.76, 0.12, 0.12), "neither"),
])
def test_decide_minutes(q, q_cov, c, c_cov, r_cov, want):
    def cmp(diff, hi, score=0.0):
        return pd.DataFrame([{"slice": "headline", "metric": "pinball_minutes", "diff": diff, "lo": diff - .05, "hi": hi},
                             {"slice": "headline", "metric": "score", "diff": score, "lo": 0, "hi": 0}])
    out = {"keys": {"a": "minutes_quantile", "b": "minutes_quantile_cqr"}, "results": {"a": cmp(*q), "b": cmp(*c)},
           "reports": {"quantile": _report(*q_cov), "quantile_cqr": _report(*c_cov), "residual": _report(*r_cov)}}
    assert M.decide_minutes(out) == want
    out["results"]["b"] = cmp(*c, score=1e-4)
    with pytest.raises(ValueError, match="score != 0"):
        M.decide_minutes(out)


def test_residual_bins_survive_ties_and_lookup_matches_fit():
    m = M.Composite(["f"], hgb=SMALL)
    m.fit_info = {}
    y = pd.Series(np.r_[np.full(300, 5.0), np.arange(1, 701) % 40 + 1.0])
    season = pd.Series(np.r_[np.full(500, 2023), np.full(500, 2024)])
    x = pd.DataFrame({"f": np.r_[np.zeros(300), np.linspace(1, 9, 700)]})
    import unittest.mock as um
    oof = np.r_[np.zeros(300), np.linspace(1, 30, 700)]          # 30% tie at the minimum: bin 0 is empty
    with um.patch.object(M.Composite, "_oof", lambda self, *a, **k: oof.copy()):
        r = m._fit_residual(x, y, season, np.zeros(len(y), bool))
    assert np.isfinite(r["table"]).all()
    resid = y.to_numpy() - oof
    np.testing.assert_allclose(r["table"][0], np.quantile(resid, list(M.MINUTES_Q.values())))   # pooled fallback
    m.models["minutes_resid"] = r
    b = np.searchsorted(r["edges"], oof, side="right")
    i = int(np.bincount(b).argmax())
    on_edge = r["edges"][i - 1:i] if i else r["edges"][:1]       # a value exactly on an edge uses the fit's bin
    q = m.minutes_quantiles(None, on_edge, sort=False)
    want = np.clip(on_edge[:, None] + r["table"][np.searchsorted(r["edges"], on_edge, side="right")],
                   M.MIN_PLAYED, M.MAX_MINUTES)
    np.testing.assert_allclose(q, want)
    j = np.searchsorted(r["edges"], on_edge, side="right")[0]
    assert ((oof == on_edge[0]) <= (b == j)).all()               # fit put rows equal to that edge in the same bin


def test_cqr_offsets_come_from_out_of_fold_tails(df, mdist):
    model = mdist[0]
    if model.minutes_dist != "quantile_cqr":
        pytest.skip("quantile_cqr arm only")
    tr = df[(df["split"] == "train") & (df["played"] == 1)]
    x = model.binner.transform(tr[model.features])
    y = tr["minutes"].to_numpy()
    val = tr["nba_player_id"].isin(model.val_players).to_numpy()
    want = {}
    for k, side in (("minutes_p10", "lo"), ("minutes_p90", "hi")):
        oof = np.full(len(tr), np.nan)
        for s in (2023, 2024):
            held = (tr["season"] == s).to_numpy()
            m = _refit(model._quantile_model(M.MINUTES_Q[k]), x, y, ~held, val)
            oof[held] = m.predict(x[held])
        want[side] = np.quantile(oof - y if side == "lo" else y - oof, 0.9)
    assert model.models["minutes_cqr"] == pytest.approx(want)
    valid = df[df["split"] == "valid"]
    xv = model.binner.transform(valid[model.features])
    raw = np.column_stack([model.models[k].predict(xv) for k in M.MINUTES_QCOLS])
    raw[:, 0] -= want["lo"]
    raw[:, 2] += want["hi"]
    np.testing.assert_allclose(model.predict(valid)[M.MINUTES_QCOLS].to_numpy(),
                               np.clip(np.sort(raw, axis=1), M.MIN_PLAYED, M.MAX_MINUTES))


def test_minutes_study_end_to_end(tmp_path):
    d = make_features(seed=2)
    d.to_parquet(tmp_path / M.CURRENT, index=False)
    import unittest.mock as um
    with um.patch.object(M, "fit_arm", lambda d, drop=(), hgb=None, **opts: _fit_small(d, drop, **opts)):
        out = M.ablate(tmp_path, boot=20, log=False, study="minutes", save_dir=tmp_path / "out", stopping="auto")
    assert {m.stopping for m in out["fitted"].values()} == {"auto"}          # --stopping reaches every arm
    assert out["decision"] in ("quantile", "residual", "neither")
    assert out["table"]["score"].abs().max() < 1e-12                  # only minutes differ between the arms
    assert set(out["minutes_diag"]["arm"]) == {"residual", "quantile", "quantile_cqr"}
    assert {"endpoint_ties", "n_iter.minutes", "headline.cover_minutes_80_lo"} <= set(out["minutes_diag"])
    assert (out["minutes_diag"].loc[out["minutes_diag"]["arm"] == "residual", "crossing"] == 0).all()
    (saved,) = (tmp_path / "out").iterdir()
    assert {"minutes_diagnostics.csv", "decision.txt"} <= {f.name for f in saved.iterdir()}


# ---------------------------------------------------------------------------------------------- make%

def _makes_cmp(fg=(-1e-3, -1e-4, -.01, -.01), ft=(-1e-3, -1e-4, -.01, -.01), other=0.0):
    """A makes comparison table: per stat (wse diff, its CI upper bound, dev diff, ev_dev diff)."""
    rows = [("score", -1e-4, -2e-4, 0.0), ("dev_pts", other, other, other), ("mae_minutes", 0.0, 0.0, 0.0)]
    for (mk, pct), (wse, hi, dev, ev) in zip(M.MAKE_STATS.items(), (fg, ft)):
        rows += [(f"wse_{pct}", wse, hi, wse - 1e-3), (f"dev_{mk}", dev, dev + .01, dev - .01),
                 (f"ev_dev_{mk}", ev, ev + .01, ev - .01)]
    t = pd.DataFrame([{"slice": "headline", "metric": m, "diff": d, "hi": hi, "lo": lo} for m, d, hi, lo in rows])
    return {"keys": {"make% betabin vs shrunk": M.MAKES_KEY}, "results": {"make% betabin vs shrunk": t}}


@pytest.mark.parametrize("fg, ft, want", [
    ((-1e-3, -1e-4, -.01, -.01), (-1e-3, -1e-4, -.01, -.01), {"fgm": "betabin", "ftm": "betabin"}),
    ((-1e-3, 1e-4, -.01, -.01), (-1e-3, -1e-4, -.01, -.01), {"fgm": "shrunk", "ftm": "betabin"}),   # FG CI touches 0
    ((1e-3, 2e-3, -.01, -.01), (-1e-3, -1e-4, .01, -.01), {"fgm": "shrunk", "ftm": "shrunk"}),      # FT dev regresses
    ((-1e-3, -1e-4, -.01, 1e-4), (-1e-3, -1e-4, -.01, -.01), {"fgm": "shrunk", "ftm": "betabin"}),  # FG ev_dev worse
    ((0.0, 1e-4, 0.0, 0.0), (0.0, 1e-4, 0.0, 0.0), {"fgm": "shrunk", "ftm": "shrunk"}),             # a tie
])
def test_decide_makes(fg, ft, want):
    assert M.decide_makes(_makes_cmp(fg, ft)) == want
    with pytest.raises(ValueError, match="outside make%"):
        M.decide_makes(_makes_cmp(fg, ft, other=1e-6))


def _history_frame():
    """Two players: p1 plays 2024 (3 games, one missed) and 2025 (3 games); p2 only 2025 (his 2024 from the file)."""
    rows = [  # player, season, date, played, fgm, fga, ftm, fta
        (1, 2024, "2023-11-01", 1, 4, 10, 2, 2), (1, 2024, "2023-11-03", 0, 0, 0, 0, 0),
        (1, 2024, "2023-11-05", 1, 6, 12, 1, 4),
        (1, 2025, "2024-11-02", 1, 5, 9, 3, 4), (1, 2025, "2024-11-04", 0, 0, 0, 0, 0),
        (1, 2025, "2024-11-06", 1, 2, 8, 0, 0),
        (2, 2025, "2024-11-02", 1, 1, 3, 2, 2), (2, 2025, "2024-11-05", 1, 4, 5, 0, 1),
    ]
    df = pd.DataFrame(rows, columns=["nba_player_id", "season", "game_date", "played", "fgm", "fga", "ftm", "fta"])
    df["game_date"] = pd.to_datetime(df["game_date"])
    return df.iloc[::-1].reset_index(drop=True)                          # out of date order on purpose


PS = pd.DataFrame({"PLAYER_ID": [2, 1], "season": [2024, 2023], "GP": [10, 50],
                   "FGM": [2.5, 9.9], "FGA": [5.0, 20.0], "FTM": [1.0, 3.0], "FTA": [1.5, 4.0]})


def test_add_make_history_is_as_of_before_the_game():
    df = _history_frame()
    h = F.add_make_history(df, PS)
    assert list(h.index) == list(df.index) and h["fgm"].equals(df["fgm"])        # rows keep their order
    key = h.set_index(["nba_player_id", "game_date"])
    p1 = key.loc[1].sort_index()
    np.testing.assert_array_equal(p1["mk_szn_fgm"], [0, 4, 4, 0, 5, 5])          # earlier games only, per season
    np.testing.assert_array_equal(p1["mk_szn_fta"], [0, 2, 2, 0, 4, 4])
    np.testing.assert_array_equal(p1["mk_prev_fgm"], [495.0] * 3 + [10.0] * 3)  # 2024: file (9.9 x 50); 2025: frame
    np.testing.assert_array_equal(p1["mk_prev_fga"], [1000.0] * 3 + [22.0] * 3)
    p2 = key.loc[2].sort_index()
    np.testing.assert_array_equal(p2["mk_szn_fga"], [0, 3])
    np.testing.assert_array_equal(p2["mk_prev_fgm"], [25.0, 25.0])                # no 2024 rows: the file's line
    assert F.add_make_history(df)["mk_prev_fga"].isna().sum() == 5                # without the file: blank
    # no peeking: changing a game's box score moves no history column of that game or an earlier one
    moved = df.copy()
    i = moved.index[(moved["nba_player_id"] == 1) & (moved["game_date"] == "2024-11-04")][0]
    moved.loc[i, ["fgm", "fga", "ftm", "fta"]] = [9, 9, 9, 9]
    h2 = F.add_make_history(moved, PS)
    upto = (df["season"] == 2025) & (df["nba_player_id"] == 1) & (df["game_date"] <= "2024-11-04")
    pd.testing.assert_frame_equal(h.loc[upto, M.MAKE_HISTORY_COLS], h2.loc[upto, M.MAKE_HISTORY_COLS])
    assert not h.loc[~upto & (df["season"] == 2025) & (df["nba_player_id"] == 1), "mk_szn_fgm"].equals(
        h2.loc[~upto & (df["season"] == 2025) & (df["nba_player_id"] == 1), "mk_szn_fgm"])


def test_betabin_posterior_mean_by_hand():
    prior = {"mu": {1: 0.4}, "mu_pooled": 0.5, "kappa0": 100.0, "kappa1": 300.0}
    # last season 50/100 -> prior mean (50 + 0.4 x 100) / 200 = 0.45; strength 1 / (1/201 + 1/301) - 1 = 119.52
    # this season 10/20 -> (10 + 0.45 x 119.52) / (20 + 119.52)
    got = M.betabin_pct(prior, [1, 1, 3], [10, 3, 0], [20, 5, 0], [50, np.nan, 0], [100, np.nan, 0])
    np.testing.assert_allclose(got[:2], [0.4571674352860, 0.4125589677903])   # second: no last season, mean 0.4
    assert got[2] == pytest.approx(0.5)                                        # unseen group, nothing yet: pooled
    mu, k = M._prior_mean_strength(prior, [1], [50], [100])
    assert mu[0] == pytest.approx(0.45) and k[0] == pytest.approx(119.51992031872)
    assert list(M._prior_group([1.0, 5, np.nan, 2.4, 7])) == [1, 5, 0, 2, 0]


def test_fit_make_prior_recovers_simulated_prior():
    rng = np.random.default_rng(3)
    n = 4000
    mu_g, k0, k1 = {1: 0.42, 5: 0.56}, 80.0, 400.0
    group = rng.choice([1, 5], n)
    true_last = rng.beta(np.vectorize(mu_g.get)(group) * k0, (1 - np.vectorize(mu_g.get)(group)) * k0)
    prev_a = np.where(rng.random(n) < 0.3, 0, rng.integers(50, 1500, n))       # 30% with no last season
    prev_m = rng.binomial(prev_a, true_last)
    true_now = np.where(prev_a > 0, rng.beta(true_last * k1, (1 - true_last) * k1),
                        rng.beta(np.vectorize(mu_g.get)(group) * k0, (1 - np.vectorize(mu_g.get)(group)) * k0))
    att = rng.integers(0, 1200, n)
    made = rng.binomial(att, true_now)
    pr = M.fit_make_prior(made, att, prev_m, np.where(prev_a > 0, prev_a, np.nan), group)
    assert pr["mu"][1] == pytest.approx(0.42, abs=0.01) and pr["mu"][5] == pytest.approx(0.56, abs=0.01)
    assert pr["kappa0"] == pytest.approx(k0, rel=0.25) and pr["kappa1"] == pytest.approx(k1, rel=0.35)
    assert pr["n"] == int((att > 0).sum()) and pr["loglik"] > pr["loglik_pooled"]
    assert pr["mu_pooled"] == pytest.approx(made.sum() / att.sum())


@pytest.fixture(scope="module")
def hist_df(df):
    return df                                       # make_features adds the make% inputs


@pytest.fixture(scope="module")
def bb(hist_df):
    return M.fit_arm(hist_df, hgb=SMALL, make_pct="betabin", minutes_dist="none")


def test_make_pct_switch_changes_only_makes(hist_df, fitted, bb):
    model = bb[0]
    valid = hist_df[hist_df["split"] == "valid"]
    pd.testing.assert_frame_equal(model.predict(valid), fitted[0].predict(valid)[M.OUTPUTS])   # the default
    base = M.reuse_arm(fitted[0], hist_df, make_pct="shrunk")[0].predict(valid)[M.OUTPUTS]
    pred = model.predict(valid)
    pd.testing.assert_frame_equal(pred.drop(columns=["fgm", "ftm"]), base.drop(columns=["fgm", "ftm"]))
    h = M.MAKE_HISTORY["fgm"]
    want = M.betabin_pct(model.models["make_prior"]["fgm"], M._prior_group(valid["position"]), valid[h["szn_m"]],
                         valid[h["szn_a"]], valid[h["prev_m"]], valid[h["prev_a"]])
    np.testing.assert_allclose(pred["fgm"], pred["fga"] * want)
    assert not np.allclose(pred["fgm"], base["fgm"])
    shrunk, _ = M.reuse_arm(model, hist_df, make_pct="shrunk")                  # the same fit, the old make%
    pd.testing.assert_frame_equal(shrunk.predict(valid), base)
    mixed, _ = M.reuse_arm(model, hist_df, make_pct={"fgm": "betabin", "ftm": "shrunk"})
    m = mixed.predict(valid)
    np.testing.assert_allclose(m["fgm"], pred["fgm"])
    np.testing.assert_allclose(m["ftm"], base["ftm"])
    assert "beta-binomial" in model.params()["makes"] and model.params()["makes"].count("beta-binomial") == 2
    assert model.fit_info["make_prior.fgm.kappa1"] > 0
    assert any(k.startswith("make_prior.ftm.mu_pos") for k in model.fit_info)
    assert model.make_methods() == {"fgm": "betabin", "ftm": "betabin"}


def test_make_prior_is_fit_on_training_rows_only(hist_df, bb):
    tr = hist_df[hist_df["split"] == "train"]
    t = M.player_season_totals(tr, "ftm")
    want = M.fit_make_prior(t["made"], t["att"], t["prev_m"], t["prev_a"], t["group"])
    got = bb[0].models["make_prior"]["ftm"]
    assert got["mu"] == pytest.approx(want.pop("mu")) and {k: got[k] for k in want} == pytest.approx(want)


def test_make_pct_settings_are_checked(df, hist_df):
    train = df[df["split"] == "train"].drop(columns=M.MAKE_HISTORY_COLS)
    for bad in ("beta", {"fgm": "betabin"}, {"fgm": "betabin", "ftm": "x"}):
        with pytest.raises(ValueError, match="make_pct must be"):
            M.Composite(M.feature_list(), make_pct=bad).fit(train)
    with pytest.raises(ValueError, match="MAKE_HISTORY"):
        M.Composite(M.feature_list()).fit(train)                                # default betabin, no history
    model = M.Composite(M.feature_list(), hgb=SMALL, minutes_dist="none", make_pct="shrunk").fit(train)  # no prior
    model.make_pct = "betabin"
    with pytest.raises(ValueError, match="no prior"):
        model.predict(hist_df[hist_df["split"] == "valid"])
    with pytest.raises(ValueError, match="change the fit"):
        M.reuse_arm(model, hist_df, calibration="isotonic")


def test_missing_make_history_raises_never_zero(bb, hist_df):
    """No silent fallback: a frame without the make% inputs raises at fit, predict and in the studies."""
    valid = hist_df[hist_df["split"] == "valid"]
    for drop in (M.MAKE_HISTORY_COLS, ["mk_prev_fga"], ["mk_szn_ftm"]):
        with pytest.raises(ValueError, match="MAKE_HISTORY"):
            bb[0].predict(valid.drop(columns=drop))
        with pytest.raises(ValueError, match="MAKE_HISTORY"):
            M.require_make_history(valid.drop(columns=drop))
    assert M.require_make_history(valid) is valid
    assert not hasattr(M, "add_make_history")
    shrunk = M.reuse_arm(bb[0], hist_df, make_pct="shrunk")[0]
    shrunk.predict(valid.drop(columns=M.MAKE_HISTORY_COLS))                     # shrunk doesn't need them


def test_partial_frame_predicts_like_the_full_frame(bb, hist_df):
    """Serving scores a few dates: the later rows alone give the same line as the full frame (makes included)."""
    valid = hist_df[hist_df["split"] == "valid"]
    late = valid[valid["game_date"] >= valid["game_date"].quantile(0.8)]
    assert (late["mk_szn_fga"] > 0).all()
    pd.testing.assert_frame_equal(bb[0].predict(late), bb[0].predict(valid).loc[late.index])


def test_studies_refuse_frames_without_make_history(tmp_path, df):
    df.drop(columns=M.MAKE_HISTORY_COLS).to_parquet(tmp_path / M.CURRENT, index=False)
    with pytest.raises(ValueError, match="MAKE_HISTORY"):
        M.run_makes_loso(tmp_path, boot=10, save_dir=None)
    with pytest.raises(ValueError, match="MAKE_HISTORY"):
        M.ablate(tmp_path, boot=0, log=False, study="makes", save_dir=None)


def test_makes_study_end_to_end(tmp_path):
    d = make_features(seed=4)
    d.to_parquet(tmp_path / M.CURRENT, index=False)
    import unittest.mock as um
    calls = []

    def fit_small(d, drop=(), hgb=None, **opts):
        calls.append(opts)
        return _fit_small(d, drop, **opts)

    with um.patch.object(M, "fit_arm", fit_small), um.patch.object(F, "load_player_seasons", lambda: PS.iloc[:0]), \
            um.patch.object(M, "v0_bar_scored", lambda ref: M.fit_arm(ref, make_pct="shrunk")[1]):
        out = M.ablate(tmp_path, boot=20, log=False, study="makes", save_dir=tmp_path / "out")
    assert len(calls) == 2 and calls[0]["make_pct"] == "shrunk"                 # the arms share one fit (+ the bar)
    assert out["fitted"]["betabin"].models is out["fitted"]["shrunk"].models
    assert set(out["decision"]) == {"fgm", "ftm"} and set(out["decision"].values()) <= set(M.MAKE_PCTS)
    assert {"headline", "last_season", "szn_att_0"} <= set(out["makes_diag"]["slice"])
    assert (out["make_prior"]["shrunk_rebuilt_share"] >= 0).all()
    assert set(out["make_prior"]["converged"]) <= {0, 1} and "converged_pooled" in out["make_prior"]
    t = out["table"].set_index("comparison").loc["make% beta-binomial vs shrunk"]
    assert t["mae_minutes"] == 0 and t["d_ev_dev_fga"] == 0 and t["wse_fg_pct"] != 0
    (saved,) = (tmp_path / "out").iterdir()
    assert {"makes_diag.csv", "make_prior.csv", "decision.txt", "compare_makes_betabin.csv"} <= {
        f.name for f in saved.iterdir()}


def test_stopping_study_logs_n_iter(tmp_path, monkeypatch):
    """The stopping study end to end, logged to a local MLflow store: each arm's child run has the stopping params
    and every fit's n_iter_ (a param summary and one fit.n_iter.* metric per fit)."""
    mlflow = pytest.importorskip("mlflow")
    import functools
    import unittest.mock as um

    from fbb.ml import tracking
    monkeypatch.setattr(tracking, "LOCAL_DIR", tmp_path / "mlruns")
    monkeypatch.setattr(tracking, "start_run", functools.partial(tracking.start_run, env={}))   # never the real store
    d = make_features(seed=5)
    d.to_parquet(tmp_path / M.CURRENT, index=False)
    with um.patch.object(M, "fit_arm", lambda d, drop=(), hgb=None, **opts: _fit_small(d, drop, **opts)), \
            um.patch.object(F, "load_player_seasons", lambda: PS.iloc[:0]), \
            um.patch.object(M, "v0_bar_scored", lambda ref: M.fit_arm(ref, minutes_dist="none")[1]):
        out = M.ablate(tmp_path, boot=20, log=True, study="stopping", save_dir=None)
    assert out["fitted"]["auto"].stopping == "auto" and out["fitted"]["grouped_cqr"].stopping == "grouped"
    runs = mlflow.search_runs(experiment_names=["projections"], output_format="list")
    children = {r.data.tags["arm"]: r for r in runs if "arm" in r.data.tags}
    assert set(children) == set(M.STOP_ARMS)
    for arm, r in children.items():
        model = out["fitted"][arm]
        assert r.data.params["es_validation_group"] == ("row (random)" if arm == "auto" else "nba_player_id")
        assert r.data.params["n_iter"] == model.params()["n_iter"]
        if arm != "auto":
            assert r.data.params["es_val_players_sha"] == M.val_players_sha(model.val_players)
            assert r.data.params["best_iter"] == model.params()["best_iter"]
            assert "fit.best_iter.p_play" in r.data.metrics and "fit.loss_gap.p_play" in r.data.metrics
        fits = {k for k in model.fit_info if k.startswith("n_iter.")}
        assert {f"fit.{k}" for k in fits} <= set(r.data.metrics) and "fit.n_iter.p_play" in r.data.metrics
    assert "fit.n_iter.oof_minutes_p10.2023" in children["grouped_cqr"].data.metrics
    parent = next(r for r in runs if "arm" not in r.data.tags)
    assert "valid.headline.score_stopping_grouped" in parent.data.metrics


def test_refit_study_logs_stopped_and_fixed_n_iter(tmp_path, monkeypatch):
    """The refit study logged to a local MLflow store: the refit arm's child run has the per-fit stopped and final
    n_iter, the multiplier and a tag that the final fit doesn't stop; the grouped arm has neither."""
    mlflow = pytest.importorskip("mlflow")
    import functools
    import unittest.mock as um

    from fbb.ml import tracking
    monkeypatch.setattr(tracking, "LOCAL_DIR", tmp_path / "mlruns")
    monkeypatch.setattr(tracking, "start_run", functools.partial(tracking.start_run, env={}))   # never the real store
    make_features(seed=5).to_parquet(tmp_path / M.CURRENT, index=False)
    with um.patch.object(M, "fit_arm", lambda d, drop=(), hgb=None, **opts: _fit_small(d, drop, **opts)), \
            um.patch.object(F, "load_player_seasons", lambda: PS.iloc[:0]), \
            um.patch.object(M, "v0_bar_scored", lambda ref: M.fit_arm(ref, minutes_dist="none")[1]):
        out = M.ablate(tmp_path, boot=20, log=True, study="refit", save_dir=None, refit_mult=1.2)
    assert out["fitted"]["refit"].refit_mult == 1.2 and out["fitted"]["grouped"].stopping == "grouped"
    runs = mlflow.search_runs(experiment_names=["projections"], output_format="list")
    children = {r.data.tags["arm"]: r for r in runs if "arm" in r.data.tags}
    r, g = children["refit"], children["grouped"]
    assert r.data.tags["final_fit_early_stopping"] == "off" and "final_fit_early_stopping" not in g.data.tags
    model = out["fitted"]["refit"]
    assert r.data.params["refit_mult"] == "1.2" and "refit_mult" not in g.data.params
    assert r.data.params["n_iter_stopped"] == model.params()["n_iter_stopped"] and "n_iter_stopped" not in g.data.params
    assert r.data.params["n_iter"] == model.params()["n_iter"]
    assert "fit.n_iter_stopped.minutes" in r.data.metrics and "fit.n_iter_stopped.oof_mean.2023" in r.data.metrics
    parent = next(x for x in runs if "arm" not in x.data.tags)
    assert {"valid.headline.score_refit", "valid.headline.score_vs_v0_bar"} <= set(parent.data.metrics)


def test_loso_folds():
    assert M.loso_folds([2025, 2022, 2023, 2024, 2026]) == {
        2022: (2023, 2024), 2023: (2022, 2024), 2024: (2022, 2023), 2025: (2022, 2023, 2024)}   # test never scored
    assert M.loso_folds([2023, 2024, 2025]) == {2023: (2024,), 2024: (2023,), 2025: (2023, 2024)}
    assert M.loso_folds([2024, 2025]) == {2025: (2024,)}                    # one training season: nothing to hold out


def test_makes_loso_by_hand(hist_df, bb):
    out = M.makes_loso(hist_df, boot=50)
    assert list(zip(out["held_out"], out["stat"])) == [(s, mk) for s in (2023, 2024, 2025) for mk in ("fgm", "ftm")]
    for _, r in out.iterrows():
        mk = r["stat"]
        att, pct, league = M.MAKES[mk]
        fit_on = [int(x) for x in r["fit_on"].split(",")]
        assert r["held_out"] not in fit_on
        t = M.player_season_totals(hist_df[hist_df["season"].isin(fit_on)], mk)
        pr = M.fit_make_prior(t["made"], t["att"], t["prev_m"], t["prev_a"], t["group"])
        assert r["kappa0"] == pytest.approx(pr["kappa0"]) and r["converged"] in (0, 1)
        v = hist_df[(hist_df["season"] == r["held_out"]) & (hist_df["played"] == 1) & (hist_df[att] > 0)]
        v = v[E.headline_rows(v)]
        h = M.MAKE_HISTORY[mk]
        y = v[mk] / v[att]
        bb_pct = M.betabin_pct(pr, M._prior_group(v["position"]), v[h["szn_m"]], v[h["szn_a"]], v[h["prev_m"]],
                               v[h["prev_a"]])
        sh_pct = v[pct].fillna(league).clip(0, 1)
        wse = {m: float((v[att] * (p - y) ** 2).sum() / v[att].sum()) for m, p in (("b", bb_pct), ("s", sh_pct))}
        assert r["rows"] == len(v)
        assert r["wse_betabin"] == pytest.approx(wse["b"]) and r["wse_shrunk"] == pytest.approx(wse["s"])
        assert r["wse_diff"] == pytest.approx(wse["b"] - wse["s"]) and r["lo"] <= r["hi"]
    # the validation fold is the makes study's own fit: same prior as Composite.fit on the training seasons
    v25 = out[(out["held_out"] == 2025) & (out["stat"] == "ftm")].iloc[0]
    assert v25["kappa1"] == pytest.approx(bb[0].models["make_prior"]["ftm"]["kappa1"])


def test_run_makes_loso_saves(tmp_path, df):
    import unittest.mock as um

    df.to_parquet(tmp_path / M.CURRENT, index=False)
    with um.patch.object(F, "load_player_seasons", lambda: PS.iloc[:0]):
        out = M.run_makes_loso(tmp_path, boot=10, save_dir=tmp_path / "out")
    (saved,) = (tmp_path / "out").iterdir()
    assert saved.name.startswith("loso-") and len(pd.read_csv(saved)) == len(out) == 6


def test_main_makes_loso_dispatch(monkeypatch):
    calls = []
    monkeypatch.setattr(M, "run_makes_loso", lambda *a, **k: calls.append("loso"))
    monkeypatch.setattr(M, "ablate", lambda *a, **k: calls.append("ablate"))
    M.main(["makes", "--loso", "--boot", "0"])
    assert calls == ["loso"]


def test_refit_with_other_features_uses_them_for_p_play(df):
    """p_play_features reads the fitted classifier's columns, so fit() must not see the previous fit's."""
    m = M.Composite(M.feature_list(), hgb=SMALL).fit(df[df["split"] == "train"])
    m.features = [c for c in m.features if c != "missed_streak"]
    m.fit(df[df["split"] == "train"])
    assert "missed_streak" not in m.p_play_features


def test_params_report_the_fallback_a_model_really_has(fitted):
    import copy

    model = fitted[0]
    assert model.params()["p_play_fallback"].startswith("v0's streak")
    old = copy.copy(model)                         # as unpickled from v1 / v2: no lookup, no instance setting
    old.models = {k: v for k, v in model.models.items() if k != "p_play_fallback"}
    old.__dict__.pop("p_play_fallback", None)
    assert old.p_play_fallback == "v0_streak"      # the class default would claim it ...
    assert old.params()["p_play_fallback"] == "none"   # ... params() doesn't
