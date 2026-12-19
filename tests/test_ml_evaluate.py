"""fbb.ml.evaluate: losses, populations, slices, the date bootstrap and paired comparisons, on made-up rows."""
import numpy as np
import pandas as pd
import pytest

from fbb.ml import evaluate as E


def make_scored(n=4000, seed=0, season=2025):
    """Rows over 150 dates; predictions = truth's mean plus noise, so losses are positive but finite."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-10-22", periods=150, freq="D")
    df = pd.DataFrame({
        "nba_player_id": np.arange(n) // 60, "game_id": [f"g{i % 60:03d}" for i in range(n)],
        "season": season, "game_date": dates[np.arange(n) % 150],
        "extended": (rng.random(n) < 0.1).astype(int), "stint_game_no": rng.integers(1, 40, n),
        "min_ewm": rng.uniform(2, 36, n), "prior_min": rng.uniform(0, 36, n), "missed_streak": rng.choice([0, 0, 0, 1, 4, 8, 20], n),
        "eliminated": (rng.random(n) < 0.05).astype(float), "clinched_top6": 0.0,
        "out_min_prev": np.where(rng.random(n) < 0.3, 20.0, 0.0)})
    p = rng.uniform(0.3, 0.98, n)
    df["played"] = (rng.random(n) < p).astype(int)
    df["pred_p_play"] = p
    mu = {s: rng.uniform(0.5, 15, n) for s in E.COUNT_STATS + ["minutes"]}
    for s, m in mu.items():
        df[s] = np.where(df.played == 1, rng.poisson(m), 0)
        df[f"pred_{s}"] = m
    for k, z in (("p10", -1.28), ("p50", 0.0), ("p90", 1.28)):         # a minutes distribution around the mean
        df[f"pred_minutes_{k}"] = np.clip(mu["minutes"] + z * np.sqrt(mu["minutes"]), 0, None)
    return df


def test_poisson_deviance_matches_sklearn():
    metrics = pytest.importorskip("sklearn.metrics")
    y, mu = np.array([0, 1, 3, 10]), np.array([0.5, 1.0, 2.0, 12.0])
    assert E.poisson_deviance(y, mu).mean() == pytest.approx(metrics.mean_poisson_deviance(y, mu))
    assert E.poisson_deviance([0], [2.0])[0] == pytest.approx(4.0)
    assert E.poisson_deviance([5], [5.0])[0] == pytest.approx(0.0)


def test_window_and_headline():
    df = pd.DataFrame({"season": [2025, 2025, 2025], "extended": [0, 0, 1],
                       "game_date": pd.to_datetime(["2025-03-16", "2025-03-17", "2025-01-01"])})
    assert E.in_window(df).tolist() == [True, False, True]
    assert E.headline_rows(df).tolist() == [True, False, False]
    with pytest.raises(ValueError, match="WINDOW_END"):
        E.in_window(df.assign(season=2019))


def test_p_play_rows():
    # blank min_ewm (no game yet this season): last season's minutes stand in; both blank = left out
    # ...and the first row of an unextended stint stays out either way
    df = pd.DataFrame({"min_ewm": [12, 12, 12, 9.9, np.nan, np.nan, np.nan, 12, np.nan],
                       "prior_min": [np.nan, 0, 30, 30, 9, 25, np.nan, 5, 25],
                       "stint_game_no": [1, 1, 2, 5, 5, 3, 3, 4, 1], "extended": [0, 1, 0, 0, 1, 1, 1, 0, 0]})
    assert E.p_play_rows(df).tolist() == [False, True, True, False, False, True, False, True, False]   # pre-v7 files
    # v7: a head-eligible stint's first row exists whether or not he played it, so it stays in
    df["head_eligible"] = [1, 0, 0, 0, 0, 0, 0, 0, 0]
    assert E.p_play_rows(df).tolist() == [True, True, True, False, False, True, False, True, False]
    assert E.biased_first_rows(df).tolist() == [False] * 8 + [True]


def test_evaluate_headline_matches_plain_means():
    s = make_scored()
    rep = E.evaluate(s, boot=200)
    t = rep["table"].set_index(["slice", "metric"])
    h = E.headline_rows(s)
    played = h & (s.played == 1)
    want = E.poisson_deviance(s.pts[played], s.pred_pts[played]).mean()
    assert t.loc[("headline", "dev_pts"), "mean"] == pytest.approx(want)
    assert t.loc[("headline", "dev_pts"), "n"] == played.sum()
    pop = h & E.p_play_rows(s)
    assert t.loc[("headline", "pplay_brier"), "mean"] == pytest.approx(
        ((s.pred_p_play[pop] - s.played[pop]) ** 2).mean())
    r = t.loc[("headline", "dev_pts")]
    assert r["lo"] < r["mean"] < r["hi"]
    assert {"missed_16plus", "min_10_15", "min_15plus", "april", "extended_1", "teammates_out"} <= set(
        rep["table"]["slice"])


def test_bootstrap_is_seeded_and_perfect_predictions_score_zero():
    s = make_scored()
    a, b = E.evaluate(s, boot=100), E.evaluate(s, boot=100)
    pd.testing.assert_frame_equal(a["table"], b["table"])
    s = s.assign(pred_minutes=s.minutes.astype(float))
    t = E.evaluate(s, boot=50)["table"].set_index(["slice", "metric"])
    assert t.loc[("all", "mae_minutes"), ["mean", "lo", "hi"]].tolist() == [0.0, 0.0, 0.0]


def test_calibration_and_ece():
    s = pd.DataFrame({"season": 2025, "game_date": pd.Timestamp("2025-01-01"), "extended": 0, "stint_game_no": 5,
                      "min_ewm": 20.0, "prior_min": np.nan, "pred_p_play": [0.15, 0.15, 0.85, 0.85], "played": [0, 1, 1, 1]})
    cal = E.calibration(s)
    assert cal["n"].tolist() == [2, 2]
    assert cal["share_played"].tolist() == [0.5, 1.0]
    assert E.ece(cal) == pytest.approx(0.5 * 0.35 + 0.5 * 0.15)


def test_compare_paired():
    a = make_scored()
    same = E.compare(a, a.copy(), boot=100)
    assert (same["diff"].fillna(0) == 0).all()
    better = a.copy()
    better["pred_pts"] = np.where(a.played == 1, a.pts + 0.01, a.pred_pts)   # near-perfect pts
    c = E.compare(a, better, boot=200).set_index(["slice", "metric"])
    r = c.loc[("headline", "dev_pts")]
    assert r["diff"] < 0 and r["hi"] < 0
    assert c.loc[("headline", "dev_reb"), "diff"] == 0


def test_compare_needs_every_headline_row_and_checks_labels():
    a = make_scored()
    b = a.iloc[: len(a) // 2].copy()
    with pytest.raises(ValueError, match="headline rows missing"):
        E.compare(a, b, boot=0)
    c = E.compare(a, b, boot=0, allow_unmatched_headline=True)
    assert c.attrs["matched"] == len(b) and c.attrs["headline_missing_b"] == E.headline_rows(a.iloc[len(b):]).sum()
    bad = a.copy()
    bad.loc[bad.index[0], "pts"] += 1
    with pytest.raises(ValueError, match="label pts"):
        E.compare(a, bad, boot=0)


def test_compare_takes_rows_and_slices_from_ref():
    """Builds that differ in extension rows: judged on the reference build's rows and slice flags."""
    ref = make_scored()
    a = ref.assign(extended=0)                               # same rows, other flags: ignored
    extra = ref.iloc[:5].assign(game_id=[f"x{i}" for i in range(5)])   # rows only b has: ignored
    b = pd.concat([ref, extra], ignore_index=True)
    c = E.compare(a, b, ref=ref, boot=0)
    assert c.attrs["matched"] == len(ref)
    n_ext = c.set_index(["slice", "metric"]).loc[("extended_1", "pplay_brier"), "n"]
    assert n_ext == ((ref.extended == 1) & E.p_play_rows(ref)).sum()


def test_selection_score():
    a = make_scored()
    assert E.compare(a, a.copy(), boot=50).set_index(["slice", "metric"]).loc[("headline", "score"), "diff"] == 0
    b = a.copy()
    for s in E.COUNT_STATS:                                   # every expected line closer to the truth
        b[f"pred_{s}"] = (a[f"pred_{s}"] + a[s] / a.pred_p_play.clip(0.3)) / 2
    r = E.compare(a, b, boot=200).set_index(["slice", "metric"]).loc[("headline", "score")]
    assert r["diff"] < 0 and r["hi"] < 0


def test_pct_and_expected_value_losses():
    s = pd.DataFrame({"played": [1, 1, 0], "fgm": [5, 0, 0], "fga": [10, 0, 0], "ftm": [1, 0, 0], "fta": [2, 0, 0],
                      "pts": [12, 0, 0], "pred_fgm": [4.0, 3.0, 3.0], "pred_fga": [10.0, 6.0, 6.0],
                      "pred_pts": [10.0, 8.0, 8.0], "pred_p_play": [0.9, 0.9, 0.5], "min_ewm": 20.0, "prior_min": np.nan,
                      "stint_game_no": 5, "extended": 0})
    ls = E.losses(s)
    loss, rows, w = ls["wse_fg_pct"]
    assert rows.tolist() == [True, False, False] and w[0] == 10
    assert loss[0] == pytest.approx((0.4 - 0.5) ** 2)
    assert "wse_ft_pct" not in ls                              # no pred_ftm/pred_fta
    ev = ls["ev_dev_pts"][0]
    assert ev.tolist() == pytest.approx(E.poisson_deviance([12, 0, 0], [9.0, 7.2, 4.0]).tolist())


def test_two_way_bootstrap_widens_the_interval():
    """A per-player bias (errors repeat all season): dates x players gives a wider CI than dates alone."""
    s = make_scored().reset_index(drop=True)
    bias = np.random.default_rng(3).normal(0, 3, s.nba_player_id.max() + 1)
    s["pred_minutes"] = s.minutes + bias[s.nba_player_id]
    loss, rows, w = E.losses(s)["mae_minutes"]
    item = [(loss, rows, w, np.ones(len(s), bool))]
    rs = E.resamples(s, boot=300)
    (dc, wd), (pc, wp) = rs
    _, _, two = E._boot(item, rs)
    _, _, dates = E._boot(item, [(dc, wd), (pc, np.ones_like(wp))])
    width = lambda r: np.subtract(*np.nanpercentile(r[:, 0], [97.5, 2.5]))
    assert width(two) > 1.5 * width(dates)
    # chunking doesn't change the answer
    _, _, small = E._boot(item, rs, chunk=7)
    np.testing.assert_allclose(small, two)


def test_metrics_dict_names():
    rep = E.evaluate(make_scored(), boot=50)
    m = E.metrics_dict(rep, "valid")
    assert "valid.headline.dev_pts" in m and "valid.headline.dev_pts_lo" in m and "valid.pplay_ece" in m
    assert {k.split(".")[1] for k in m if k != "valid.pplay_ece"} == {"headline"}     # headline only by default
    assert any(".all." in k for k in E.metrics_dict(rep, "valid", slices_logged=None))


def test_every_metric_name_is_legal_in_mlflow():
    validation = pytest.importorskip("mlflow.utils.validation")
    for key in E.metrics_dict(E.evaluate(make_scored(), boot=20), "valid", slices_logged=None):
        validation._validate_metric_name(key)


def test_minutes_distribution_losses():
    y = np.array([10.0, 20.0, 30.0, 25.0])
    pred = {"p10": np.array([12.0, 15.0, 20.0, 25.0]), "p50": np.array([15.0, 20.0, 25.0, 30.0]),
            "p90": np.array([18.0, 20.0, 28.0, 35.0])}
    out = E.minutes_dist_losses(y, pred, np.ones(4, bool))
    np.testing.assert_allclose(out["pinball_minutes_p10"][0], [0.9 * 2, 0.1 * 5, 0.1 * 10, 0.0])
    np.testing.assert_allclose(out["pinball_minutes_p90"][0], [0.1 * 8, 0.0, 0.9 * 2, 0.1 * 10])
    np.testing.assert_allclose(out["below_minutes_p10"][0], [1, 0, 0, 0.5])       # y on p10 counts half
    np.testing.assert_allclose(out["above_minutes_p90"][0], [0, 0.5, 1, 0])
    np.testing.assert_allclose(out["cover_minutes_80"][0], [0, 0.5, 0, 0.5])
    np.testing.assert_allclose(out["below_minutes_p10"][0] + out["above_minutes_p90"][0]
                               + out["cover_minutes_80"][0], 1)
    np.testing.assert_allclose(out["width_minutes_80"][0], [6, 5, 8, 10])
    metrics = pytest.importorskip("sklearn.metrics")       # cross-check only; not in the slim install
    assert np.isclose(out["pinball_minutes_p10"][0].mean(), metrics.mean_pinball_loss(y, pred["p10"], alpha=0.1))
