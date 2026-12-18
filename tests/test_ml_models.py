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
                                                 "valid_slices_no_race.csv", "valid_slices_iso.csv"}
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
