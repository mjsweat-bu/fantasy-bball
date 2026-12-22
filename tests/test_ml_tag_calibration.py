"""fbb.ml.tag_calibration: the fit table, clean snapshot days, the fit and its CV, on hand-made and synthetic data."""
import numpy as np
import pandas as pd
import pytest

from fbb.league import PLAY_PROB
from fbb.ml import projections as PR
from fbb.ml import tag_calibration as T

D = pd.Timestamp("2026-12-17")


def test_fit_table_joins_tags_and_outcomes_and_drops_what_it_cant_score():
    row = lambda pid, team, day: {"nba_player_id": pid, "player_name": f"P{pid}", "team": team,   # noqa: E731
                                  "game_date": pd.Timestamp(day).date(), "asof_date": D.date(), "p_play": 0.5,
                                  "minutes": 20.0}
    rows = pd.DataFrame([row(1, "BOS", "2026-12-17"), row(1, "BOS", "2026-12-19"), row(1, "BOS", "2026-12-23"),
                         row(2, "NYK", "2026-12-17"), row(3, "LAL", "2026-12-17"), row(4, "BOS", "2026-12-17"),
                         row(5, "BOS", "2026-12-17")])
    tags = pd.DataFrame({"snapshot_date": [D.date()] * 4, "nba_player_id": [1, 2, 3, 5],
                         "tag": ["ACTIVE", "OUT", "ACTIVE", None], "snap_team": ["BOS", "NYK", "DEN", "BOS"]})
    box = pd.DataFrame({"nba_player_id": [1, 9, 1, 8], "team": ["BOS", "NYK", "BOS", "LAL"],
                        "game_date": ["2026-12-17", "2026-12-17", "2026-12-19", "2026-12-17"],
                        "minutes": [30.0, 25.0, 0.0, 20.0]})
    t = T.fit_table(rows, tags, box)
    got = {(r.nba_player_id, str(r.game_date.date())): (r.h, r.tag, r.played) for r in t.itertuples()}
    assert got == {(1, "2026-12-17"): (0, "ACTIVE", 1),      # played
                   (1, "2026-12-19"): (2, "ACTIVE", 0),      # in the box score with 0 minutes
                   (2, "2026-12-17"): (0, "OUT", 0),         # his team played, he isn't in the box score
                   (5, "2026-12-17"): (0, "ACTIVE", 0)}      # no tag counts as ACTIVE
    # dropped: 12-23 (no box score yet), player 3 (his tag row is on DEN: traded), player 4 (no tag row)
    assert list(t.columns) == T.COLUMNS


def test_clean_days_need_every_tag_before_the_first_tip():
    tip = lambda d, h: pd.Timestamp(f"{d} {h}:00", tz="America/New_York")   # noqa: E731
    caps = pd.DataFrame({"snapshot_date": ["2026-11-12", "2026-11-16", "2026-12-09", "2026-12-21", "2026-12-22"],
                         "last_first_capture": [tip("2026-11-12", 21), tip("2026-11-16", 10), tip("2026-12-09", 22),
                                                tip("2026-12-21", 16), tip("2026-12-22", 11)],
                         "first_tip": [tip("2026-11-12", 19), tip("2026-11-16", 19), pd.NaT, tip("2026-12-21", 19),
                                       tip("2026-12-22", 19)]})
    assert [str(d) for d in T.clean_days(caps, last_box="2026-12-21")] == ["2026-11-16", "2026-12-21"]
    assert len(T.clean_days(caps)) == 3                       # without the box-score cutoff, today counts too


def synthetic(n_days=4, n=6000, seed=0, active=PR.ACTIVE_COEF, out_later=PR.OUT_LATER_COEF):
    """Rows drawn from the calibrated model: ACTIVE and NORMAL by `active`, OUT later days by `out_later`, OUT today
    never plays, DAY_TO_DAY plays with min(p, 0.65)."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2026-11-16", periods=n_days, freq="7D")
    t = pd.DataFrame({"snapshot_date": rng.choice(days, n), "h": rng.integers(0, 7, n),
                      "p_play": rng.uniform(0.02, 0.99, n), "minutes": rng.uniform(2, 38, n),
                      "tag": rng.choice(["ACTIVE", "NORMAL", "DAY_TO_DAY", "OUT"], n, p=[0.75, 0.05, 0.1, 0.1])})
    t["game_date"] = t["snapshot_date"] + pd.to_timedelta(t["h"], unit="D")
    q = T.mapped_p(t, PLAY_PROB, active=active, out_later=out_later)
    t["played"] = (rng.random(n) < q).astype(int)
    return t


def test_fit_recovers_the_coefficients_it_was_generated_with():
    truth = {"const": -1.0, "logit_p": 1.2, "minutes": 0.7, "logit_p_x_minutes": -0.2, "same_day": 0.9}
    out = {"const": -1.6, "logit_p": 0.4}
    c = T.fit(synthetic(n=60000, seed=1, active=truth, out_later=out))
    for k, v in truth.items():
        assert c["active"][k] == pytest.approx(v, abs=0.12), k
    for k, v in out.items():
        assert c["out_later"][k] == pytest.approx(v, abs=0.2), k
    assert T.fit(synthetic(n=200, seed=2))["out_later"] is None           # too few OUT rows of later days: stays 0


def test_mapped_p_is_combine_p_play_row_by_row():
    rng = np.random.default_rng(4)
    tags = ["ACTIVE", "NORMAL", "DAY_TO_DAY", "OUT", "SUSPENSION", "INJURY_RESERVE", "QUESTIONABLE", "NEW_TAG"]
    t = pd.DataFrame({"p_play": rng.uniform(0.01, 0.99, 400), "minutes": rng.uniform(0, 45, 400),
                      "h": rng.choice([0, 3], 400), "tag": rng.choice(tags, 400)})
    t.loc[::17, "minutes"] = np.nan                                          # rows without minutes
    want = [PR.combine_p_play(r.p_play, r.tag, PLAY_PROB, 1.0, minutes=r.minutes, same_day=r.h == 0)
            for r in t.itertuples()]
    assert np.allclose(T.mapped_p(t, PLAY_PROB), want)
    old = [r.p_play if r.tag in PR.FULL_PLAY else (0.0 if PLAY_PROB.get(r.tag, 1.0) <= 0 else
                                                   min(r.p_play, PLAY_PROB.get(r.tag, 1.0))) for r in t.itertuples()]
    assert np.allclose(T.rule_p(t, PLAY_PROB), old)


def test_cross_validate_scores_both_arms_per_slice_and_held_out_day():
    t = synthetic(n=8000, seed=5)
    cv = T.cross_validate(t, PLAY_PROB)
    s = T.summary(cv)
    assert set(s.index) == {"all", "min15", "same_day_min15", "later_days", "out_later_days"}
    assert not np.isnan(cv["oof"]).any() and len(cv["oof"]) == len(t)
    assert (s["fit_logloss"] < s["rule_logloss"]).all() and s.loc["all", "fit_brier"] < s.loc["all", "rule_brier"]
    assert s.loc["all", "n"] == int((t["tag"] != "OUT").sum())                # OUT rows are scored on their own
    assert len(cv["by_day"]) == 2 * t["snapshot_date"].nunique()
    cal = T.calibration(t, cv["rule"], cv["oof"])
    assert cal["n"].sum() == len(t) and {"played", "rule", "fit"} <= set(cal.columns)
