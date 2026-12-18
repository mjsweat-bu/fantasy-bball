"""fbb.ml.models: the composite HGB model and the ablation runner, on made-up feature rows."""
import numpy as np
import pandas as pd
import pytest

from fbb.ml import evaluate as E
from fbb.ml import features as F
from fbb.ml import models as M

SMALL = {"max_iter": 15}     # quick fits; the shape of the code path is what's under test


@pytest.fixture(autouse=True)
def one_thread():
    """On small data OpenMP start-up and barriers dominate HGB's fit (3x slower on a 2-core Mac at 4 threads)."""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="openmp"):
        yield


def make_features(n_players=60, n_games=40, seed=0, extra_rows=0):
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


def test_fit_reads_training_rows_only(df):
    a, _ = M.fit_arm(df, hgb=SMALL)
    noisy = df.copy()
    v = noisy["split"] == "valid"
    noisy.loc[v, "pts"] = 999                       # valid labels can't reach the fit
    noisy.loc[v, "played"] = 1 - noisy.loc[v, "played"]
    b, _ = M.fit_arm(noisy, hgb=SMALL)
    x = df[df["split"] == "valid"]
    pd.testing.assert_frame_equal(a.predict(x), b.predict(x))


def test_fit_is_seeded(df):
    x = df[df["split"] == "valid"]
    a, _ = M.fit_arm(df, hgb=SMALL)
    b, _ = M.fit_arm(df, hgb=SMALL)
    pd.testing.assert_frame_equal(a.predict(x), b.predict(x))


def test_binner_matches_hgb_bins_and_keeps_nan():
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
    played = df[(df["split"] == "train") & (df["played"] == 1)]
    model = M.Composite(M.feature_list(), hgb=SMALL).fit(df[df["split"] == "train"])
    pred = model.predict(played)
    # Poisson fit with minutes as weights: predicted totals match actual totals on the training rows
    ratio = pred["pts"].sum() / played["pts"].sum()
    assert 0.9 < ratio < 1.1


def test_ablate_end_to_end(tmp_path, df):
    # a second build missing some non-headline (extended) rows, the way rot15 lacks some stint tails
    other = make_features(seed=1)
    other.loc[other.index[::50], "extended"] = 1
    other.to_parquet(tmp_path / M.REFERENCE, index=False)
    other[~((other["extended"] == 1) & (other.index % 100 == 0))].to_parquet(tmp_path / "alt.parquet", index=False)
    arms = {"full": (M.REFERENCE, ()), "alt": ("alt.parquet", ()), "no_race": (M.REFERENCE, ("race",))}
    comps = [("alt vs full", "full", "alt"), ("race with vs without", "no_race", "full")]
    import unittest.mock as um
    with um.patch.object(M, "fit_arm", lambda d, drop=(), hgb=None: _fit_small(d, drop)):
        out = M.ablate(tmp_path, boot=20, log=False, arms=arms, comparisons=comps)
    t = out["table"]
    assert list(t["comparison"]) == ["alt vs full", "race with vs without"]
    assert t["score"].notna().all() and (t["lo"] <= t["score"]).all() and (t["score"] <= t["hi"]).all()
    assert out["results"]["alt vs full"].attrs["matched"] < out["results"]["race with vs without"].attrs["matched"]


def _fit_small(d, drop):
    model = M.Composite(M.feature_list(drop), hgb=SMALL).fit(d[d["split"] == "train"])
    valid = d[d["split"] == "valid"]
    return model, valid.join(model.predict(valid).add_prefix("pred_"))
