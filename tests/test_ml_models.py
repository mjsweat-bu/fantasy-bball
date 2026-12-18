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
                             "espn_player_id": p, "player_name": f"p{p}", "stint_game_no": g + 1, "extended": 0})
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
    df["out_min_tonight"] = np.where(rng.random(n) < 0.3, 20.0, 0.0)
    p_play = 1 / (1 + np.exp(-(1.5 - 0.6 * df["missed_streak"])))
    df["played"] = (rng.random(n) < p_play).astype(int)
    mins = np.clip(df["min_ewm"] + rng.normal(0, 4, n), 1, 48)
    df["minutes"] = np.where(df["played"] == 1, mins, 0.0)
    for s, rate in {"pts": .5, "reb": .2, "ast": .12, "stl": .03, "blk": .02, "tov": .05, "fg3m": .06,
                    "fga": .4, "fta": .12}.items():
        df[s] = np.where(df["played"] == 1, rng.poisson(rate * mins), 0)
    df["fgm"] = rng.binomial(df["fga"], 0.47)
    df["ftm"] = rng.binomial(df["fta"], 0.78)
    return df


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


def test_makes_are_attempts_times_shrunk_pct(df, fitted):
    _, s = fitted
    np.testing.assert_allclose(s["pred_fgm"], s["pred_fga"] * s["fg_pct_shrunk"].fillna(F.LEAGUE_FG))
    np.testing.assert_allclose(s["pred_ftm"], s["pred_fta"] * s["ft_pct_shrunk"])


def test_p_play_never_reads_same_day_features(df, fitted):
    model, _ = fitted
    assert not set(F.SAME_DAY_FEATURES) & set(model.p_play_features)
    v = df[df["split"] == "valid"]
    changed = v.assign(out_min_tonight=99.0, out_shots_tonight=50.0)
    np.testing.assert_array_equal(model.predict(v)["p_play"], model.predict(changed)["p_play"])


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


def test_fit_is_seeded(df):
    """Early stopping holds out random rows (on by default above 10k rows): the seed fixes them."""
    x = df[df["split"] == "valid"]
    hgb = {**SMALL, "early_stopping": True, "validation_fraction": 0.3}
    a, _ = M.fit_arm(df, hgb=hgb)
    b, _ = M.fit_arm(df, hgb=hgb)
    pd.testing.assert_frame_equal(a.predict(x), b.predict(x))
    train = df[df["split"] == "train"]
    c = M.Composite(M.feature_list(), hgb=hgb, seed=1).fit(train)
    assert not np.allclose(a.predict(x)["pts"], c.predict(x)["pts"])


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
    order = np.argsort(raw["p_play"].to_numpy(), kind="stable")
    assert (np.diff(cal["p_play"].to_numpy()[order]) >= -1e-12).all()   # a non-decreasing map of the raw value
    assert a.params()["p_play_calibration"] == "none" and "isotonic" in b.params()["p_play_calibration"]


def test_isotonic_is_fit_on_out_of_fold_predictions(df, iso):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.isotonic import IsotonicRegression

    model = iso[0]
    tr = df[df["split"] == "train"]
    pop = E.p_play_rows(tr)
    x = model.binner.transform(tr[model.features]).loc[pop, model.p_play_features]
    y, season = tr.loc[pop, "played"].astype(int), tr.loc[pop, "season"]
    oof = np.full(len(y), np.nan)
    for s in (2023, 2024):                                         # each season scored by a model fit on the other
        held = (season == s).to_numpy()
        m = HistGradientBoostingClassifier(random_state=M.SEED, **SMALL).fit(x[~held], y[~held])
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
    oof = np.full(len(tr), np.nan)
    for s in (2023, 2024):
        held = (tr["season"] == s).to_numpy()
        m = HistGradientBoostingRegressor(random_state=M.SEED, **SMALL).fit(x[~held], tr["minutes"][~held])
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
        r = m._fit_residual(x, y, season)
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
    want = {}
    for k, side in (("minutes_p10", "lo"), ("minutes_p90", "hi")):
        oof = np.full(len(tr), np.nan)
        for s in (2023, 2024):
            held = (tr["season"] == s).to_numpy()
            m = model._quantile_model(M.MINUTES_Q[k]).fit(x[~held], y[~held])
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
        out = M.ablate(tmp_path, boot=20, log=False, study="minutes", save_dir=tmp_path / "out")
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
