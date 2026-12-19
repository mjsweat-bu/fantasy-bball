"""fbb.ml.backtest. The decision side on a made-up two-team league (as-of cutoff, week boundaries, TO sign,
percentages from sums, common random numbers, the bootstrap and the gate); the as-of-D builder on
test_ml_features' synthetic NBA (equal to the full build on day D, blind to box scores from D on, trades, opening night)."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from fbb.ml import backtest as B
from fbb.ml import features as F

SEASON = 2025
DATE0 = pd.Timestamp("2024-10-22")
PERIODS = {1: (1, 3), 2: (4, 17)}           # a short opening week and a two-week period
TEAMS = (1, 2)
N = 9                                        # players per team: 7 slots, so there are start/sit calls
POS = ["PG", "SG", "SF", "PF", "C", "PG", "SF", "C", "PF"]
BASE_LINE = {"pts": 15.0, "reb": 6.0, "ast": 4.0, "stl": 1.0, "blk": 0.6, "fg3m": 1.5, "tov": 2.0,
             "fgm": 6.0, "fga": 13.0, "ftm": 2.0, "fta": 2.6}


def pid(team, j):
    return team * 100 + j


def make_league(seed=0, remaining_games=True):
    """Two teams, every player on his own NBA team ('T<id>'), which plays every other day (offset by player).
    remaining_games=False: no NBA games after scoring period 5 (decisions later only add up real stats)."""
    rng = np.random.default_rng(seed)
    days, feat = [], []
    for mp, (lo, hi) in PERIODS.items():
        for sp in range(lo, hi + 1):
            for t in TEAMS:
                for j in range(N):
                    p = pid(t, j)
                    plays = (sp + j) % 2 == 0 and (remaining_games or sp <= 5)
                    slot = "IR" if j == N - 1 else (POS[j] if j < 5 else "UT" if j < 7 else "BE")
                    st = {c: float(rng.poisson(BASE_LINE[B.COLS[c]])) if plays and slot not in ("BE", "IR") else 0.0
                          for c in B.LINE}
                    st["FGM"], st["FTM"] = min(st["FGM"], st["FGA"]), min(st["FTM"], st["FTA"])
                    days.append({"scoring_period": sp, "matchup_period": mp, "team_id": t, "player_id": p,
                                 "lineup_slot": slot, "is_starter": slot not in ("BE", "IR"), **st})
                    if plays:
                        feat.append({"season": SEASON, "game_date": DATE0 + pd.Timedelta(days=sp - 1),
                                     "team": f"T{p}", "espn_player_id": float(p)})
    days = pd.DataFrame(days)
    feat = pd.DataFrame(feat)
    feat.index = feat.index + 1000                       # row ids are labels, not positions
    matchups = pd.DataFrame({"matchup_id": [1, 2], "matchup_period": [1, 2], "home_team_id": [1, 1],
                             "away_team_id": [2, 2], "is_playoff": [False, False]})
    res = []
    for mid, mp in ((1, 1), (2, 2)):
        lo, hi = PERIODS[mp]
        tot = {t: B.actual_totals(B.League(SEASON, matchups, None, days, 1, DATE0, {}), t, lo, hi + 1) for t in TEAMS}
        r = B.TE.compare(tot[1], tot[2])
        for c, v in zip(B.CATS, r):
            res.append({"matchup_id": mid, "team_id": 1, "stat_name": B.RESULT_STAT[c],
                        "result": {1: "WIN", 0: "TIE", -1: "LOSS"}[int(v)]})
            res.append({"matchup_id": mid, "team_id": 2, "stat_name": B.RESULT_STAT[c],
                        "result": {1: "LOSS", 0: "TIE", -1: "WIN"}[int(v)]})
    elig = {pid(t, j): {POS[j]} for t in TEAMS for j in range(N)}
    league = B.League(SEASON, matchups, pd.DataFrame(res), days, 1, DATE0, elig)
    return league, feat


def make_day(league, feat, scale=None, p_play=0.9, arms=("v0", "v1"), d=None):
    """DayInputs from a constant line per player ((1 + j / 10) x the base; `scale`: arm -> team -> {col: factor})
    on every game in the feature table's schedule from day d on."""
    games, vals = {}, {}
    sp = league.sp(feat["game_date"])
    for arm in arms:
        lines = {}
        for p, k in zip(feat["espn_player_id"].astype(int), sp):
            if d is not None and k < d:
                continue
            f = ((scale or {}).get(arm) or {}).get(p // 100, {})
            j = 1 + 0.1 * (p % 100)
            line = np.array([BASE_LINE[B.COLS[c]] * j * f.get(B.COLS[c], 1.0) for c in B.LINE])
            games.setdefault((p, int(k)), {})[arm] = (p_play, line)
            lines[p] = dict(zip(B.COLS.values(), line))
        vals[arm] = B.z9(pd.DataFrame.from_dict(lines, orient="index"))
    return B.DayInputs(games, vals)


def run_decision(league, day, mp=2, point="mid", sims=400, seed=1):
    lo, hi = PERIODS[mp]
    d = {"start": lo, "mid": lo + (hi - lo + 1) // 2}[point]
    m = next(league.matchups[league.matchups["matchup_period"] == mp].itertuples())
    return B.decide(league, day, m, point, d, lo, hi, sims, seed)


def p_cols(out):
    return {k: v for k, v in out.items() if k.startswith("p_") or k.startswith("e_")}


@pytest.fixture(scope="module")
def lg():
    return make_league()


# ---------------------------------------------------------------------------------------------- as-of (decision)

def test_league_data_on_or_after_the_decision_day_cannot_change_it(lg):
    """A decision reads the roster of day d and real stats before d; later stats, lineups and rosters don't move it."""
    league, feat = lg
    day = make_day(league, feat, {"v1": {1: {"pts": 1.3}}})
    before = run_decision(league, day)
    d = before["d"]
    days = league.days.copy()
    days.loc[days["scoring_period"] >= d, B.LINE] = 50.0         # real stats of the decision day and later
    after = days["scoring_period"] > d
    days.loc[after, "lineup_slot"] = "IR"                        # later lineups and rosters
    days.loc[after, "is_starter"] = False
    changed = B.League(league.season, league.matchups, league.results, days, league.sp0, league.date0, league.elig)
    assert p_cols(run_decision(changed, day)) == p_cols(before)
    days2 = league.days.copy()                                   # ... while real stats before d do
    days2.loc[(days2["scoring_period"] < d) & (days2["team_id"] == 1), "PTS"] += 200
    moved = B.League(league.season, league.matchups, league.results, days2, league.sp0, league.date0, league.elig)
    assert run_decision(moved, day)["p_pts_v0"] > before["p_pts_v0"]


def test_ir_players_never_play(lg):
    league, feat = lg
    day = make_day(league, feat)
    side = B.team_side(league, day, 1, 11, list(range(11, 18)))
    ir = league.days[(league.days["scoring_period"] == 11) & (league.days["team_id"] == 1)]["lineup_slot"] == "IR"
    assert (side.arms["v0"]["pp"][ir.to_numpy()] == 0).all() and side.has_game[ir.to_numpy()].any()


# ---------------------------------------------------------------------------------------------- weeks

def test_decision_points_follow_matchup_periods_not_weekdays(lg):
    league, feat = lg
    pts = B.decision_points(league)
    # period 1 = days 1-3: start day 1 (opening night: as-of rows exist now), mid-week = day 1 + 3 // 2
    # period 2 = days 4-17 (two weeks): start day 4, mid-week day 4 + 14 // 2
    assert pts == [(1, "start", 1, 1, 3), (1, "mid", 2, 1, 3), (2, "start", 4, 4, 17), (2, "mid", 11, 4, 17)]
    out = run_decision(league, make_day(league, feat, arms=("v0",)), mp=2, point="start")
    assert out["days"] == 14
    # real totals are added for days lo .. d - 1 only
    tot = B.actual_totals(league, 1, 4, 11)
    x = league.days
    want = x[(x["team_id"] == 1) & x["scoring_period"].between(4, 10) & x["is_starter"]]["PTS"].sum()
    assert tot[B.LINE.index("PTS")] == want


# ---------------------------------------------------------------------------------------------- categories

def test_fewer_turnovers_wins_the_category(lg):
    league, feat = lg
    day = make_day(league, feat, {"v0": {1: {"tov": 4.0, "pts": 2.0}}}, arms=("v0",))   # home: many more TO, PTS
    out = run_decision(league, day, mp=2, point="start")
    assert out["p_tov_v0"] < 0.05 and out["p_pts_v0"] > 0.95
    y = B.truth(league, 2, 1)
    x = league.days[league.days["matchup_period"] == 2]
    tov = x[x["is_starter"]].groupby("team_id")["TOV"].sum()
    assert y["tov"] == (1.0 if tov[1] < tov[2] else 0.5 if tov[1] == tov[2] else 0.0)


def test_percentages_come_from_summed_makes_and_attempts():
    league, feat = make_league(remaining_games=False)
    days = league.days.copy()
    days[B.LINE] = 0.0
    s1 = (days["team_id"] == 1) & days["is_starter"]
    s2 = (days["team_id"] == 2) & days["is_starter"]
    first = lambda m, sp: m & (days["scoring_period"] == sp) & (days["lineup_slot"] == "PG")  # noqa: E731
    # home: 1/1 on day 4, 4/19 on day 5 -> mean of daily % 60.5%, summed 5/20 = 25%. away: 6/20 = 30% on day 4
    days.loc[first(s1, 4), ["FGM", "FGA"]] = [1, 1]
    days.loc[first(s1, 5), ["FGM", "FGA"]] = [4, 19]
    days.loc[first(s2, 4), ["FGM", "FGA"]] = [6, 20]
    days.loc[first(s1, 4), ["FTM", "FTA"]] = [9, 10]       # FT%: home 90% vs away 80%, summed the same way
    days.loc[first(s2, 4), ["FTM", "FTA"]] = [8, 10]
    league = B.League(league.season, league.matchups, league.results, days, league.sp0, league.date0, league.elig)
    out = run_decision(league, make_day(league, feat, arms=("v0",)), mp=2, point="mid")   # no games after day 5
    assert out["p_fg_pct_v0"] == 0.0 and out["p_ft_pct_v0"] == 1.0


# ---------------------------------------------------------------------------------------------- common random numbers

def test_common_random_numbers(lg):
    league, feat = lg
    same = run_decision(league, make_day(league, feat))
    for t in B.TARGETS:
        assert same[f"p_{t}_v0"] == same[f"p_{t}_v1"]          # identical inputs -> identical answers
    assert same["changed"] == 0
    # one arm's inputs never move the other arm
    other = run_decision(league, make_day(league, feat, {"v1": {2: {"pts": 0.5}}}))
    assert all(other[f"p_{t}_v0"] == same[f"p_{t}_v0"] for t in B.TARGETS)
    assert other["p_pts_v1"] > same["p_pts_v1"]
    # paired draws: a higher mean never gives a lower count on the same random numbers
    rng = np.random.default_rng(0)
    g, u = rng.gamma(8, 1 / 8, (500, 3)), rng.random((500, 3, len(B.LINE)))
    lo = np.tile([[10.0, 5, 3, 1, 0.5, 1, 2, 5, 11, 2, 3]], (3, 1))
    a, b = B.draw_crn(np.broadcast_to(lo, (500, 3, 11)), g, u), B.draw_crn(np.broadcast_to(lo * 1.2, (500, 3, 11)), g, u)
    counts = [B.LINE.index(c) for c in ("PTS", "REB", "AST", "STL", "BLK", "TOV", "FGA", "FTA")]
    assert (b[..., counts] >= a[..., counts]).all()
    assert (a[..., B.LINE.index("FGM")] <= a[..., B.LINE.index("FGA")]).all()
    assert (a[..., B.LINE.index("FG3M")] <= a[..., B.LINE.index("FGM")]).all()


def test_poisson_inverse_cdf_matches_scipy():
    rng = np.random.default_rng(1)
    u, lam = rng.random(20000), rng.uniform(0, 60, 20000)
    lam[:100] = 0.0
    assert np.array_equal(B.poisson_inv(u, lam), stats.poisson.ppf(u, lam))


def test_changed_calls_count_only_real_choices(lg):
    league, feat = lg
    out = run_decision(league, make_day(league, feat), mp=2, point="start")
    assert out["calls"] == 0                       # every other day: at most 4-5 players with a game, 7 spots
    side = B.Side(1, np.arange(9), [{"elig": {"PG"}}] * 9, np.ones((9, 1), bool),
                  {"v0": {"pp": np.ones((9, 1)), "val": np.arange(9.0)},
                   "v1": {"pp": np.ones((9, 1)), "val": -np.arange(9.0)}}, 0)
    assert B.changed_call(side) == (1, 1)
    side.arms["v1"]["val"] = np.arange(9.0) + 5
    assert B.changed_call(side) == (1, 0)


# ---------------------------------------------------------------------------------------------- scoring

def test_paired_ci_resamples_matchups_and_gate():
    assert B.paired_ci([0.02] * 6, [1, 1, 2, 2, 3, 3], boot=200) == pytest.approx((0.02, 0.02, 0.02))
    mean, lo, hi = B.paired_ci([0.1, -0.1, 0.0, 0.05], [1, 1, 2, 3], boot=500)
    assert mean == pytest.approx(0.0125) and lo <= mean <= hi
    assert B.brier([0.5], [0.5])[0] == 0 and B.logloss([1.0], [1.0])[0] == pytest.approx(-np.log(1 - B.P_EPS))


def gate_frame(cat_shift, week_shift, n=40):
    """Decisions where v0 says 0.5 on everything and v1 moves each category's (week's) Brier by a set amount."""
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"matchup_id": np.arange(n) // 2})
    for t in B.TARGETS:
        y = rng.integers(0, 2, n).astype(float)
        shift = week_shift if t == "week" else cat_shift
        d[f"y_{t}"], d[f"p_{t}_v0"] = y, 0.5
        d[f"p_{t}_v1"] = np.where(y == 1, 0.5 - np.sqrt(0.25 + shift) + 0.5, 0.5 + np.sqrt(0.25 + shift) - 0.5)
    return d


def test_gate_is_mean_category_brier_with_a_week_guard():
    """Owner 2026-12-18: upper CI bound of the mean category Brier (v1 - v0) <= +0.009, and the P(win week) Brier
    difference (point) <= +0.01."""
    g = B.gate(gate_frame(-0.02, 0.0), boot=200)
    assert g["diff"] == pytest.approx(-0.02) and g["hi"] == pytest.approx(-0.02) and g["passes"]
    assert not B.gate(gate_frame(0.0095, 0.0), boot=200)["passes"]         # categories past the margin
    assert B.gate(gate_frame(0.0085, 0.0), boot=200)["passes"]
    g = B.gate(gate_frame(-0.02, 0.011), boot=200)                          # week guard trips
    assert g["week_diff"] == pytest.approx(0.011) and not g["passes"]
    assert B.gate(gate_frame(-0.02, 0.0099), boot=200)["passes"]
    d = gate_frame(0.0, 0.0)                                                # each category counts 1/9
    d["p_pts_v1"] = np.where(d["y_pts"] == 1, 0.0, 1.0)                     # PTS Brier 0.25 -> 1
    assert B.gate(d, boot=0)["diff"] == pytest.approx(0.75 / 9)


def test_unfinished_matchups_are_left_out(lg):
    league, _ = lg
    res = league.results[~((league.results["matchup_id"] == 2) & (league.results["stat_name"] == "TO"))]
    live = B.League(league.season, league.matchups, res, league.days, league.sp0, league.date0, league.elig)
    assert B.finished(live, live.matchups)["matchup_id"].tolist() == [1]
    assert B.finished(league, league.matchups)["matchup_id"].tolist() == [1, 2]


# ---------------------------------------------------------------------------------------------- as-of-D builder

import test_ml_features as T  # noqa: E402

KEYS = ["nba_player_id", "game_id"]


@pytest.fixture(scope="module")
def nba():
    pg, ps, pos = T.make_player_games(), T.make_player_seasons(), T.make_positions()
    return pg, ps, pos, F.build(pg, ps, pos, T.CONF), B.season_schedule(pg, T.SEASON, T.CONF)


def asof_rows(pg, ps, pos, sched, day, players, last_day=None):
    D = pd.Timestamp(T.STARTS[T.SEASON] + dt.timedelta(days=day))
    who = B.teams_asof(pg, T.SEASON, D, players)
    who["espn_player_id"] = who["nba_player_id"] + 1000.0
    build, anchors = B.asof_build(pg, ps, pos, T.SEASON, D, who, T.CONF)
    end = D + pd.Timedelta(days=(last_day or day) - day)
    return who, anchors, B.game_rows(anchors, sched, D, end)


def test_asof_rows_equal_the_full_build_on_day_d(nba):
    """For games on D itself, nothing happens between D and tip-off: the as-of-D game rows must equal the full
    build's rows of those games in every model input (schedule, opp_*, race, teammates out, make% inputs ...)."""
    pg, ps, pos, full, sched = nba
    checked = 0
    for day in (3, 9, 14, 18, 25):
        D = pd.Timestamp(T.STARTS[T.SEASON] + dt.timedelta(days=day))
        on_d = full[(full.season == T.SEASON) & (full.game_date == D)]
        if on_d.empty:
            continue
        who, _, g = asof_rows(pg, ps, pos, sched, day, set(on_d.nba_player_id))
        m = on_d.merge(g, on=KEYS, suffixes=("", "_asof"))
        assert len(m) >= len(on_d) - 1                    # (a player whose last team isn't today's would drop out)
        for col in F.INPUT_COLUMNS:
            assert T.frame_equal(m[col], m[f"{col}_asof"]), (day, col)
        checked += len(m)
    assert checked >= 20


def test_box_scores_from_d_on_are_never_read(nba):
    """Rewrite every box score dated D or later (stats, minutes, results; a fringe player's games dropped): the
    as-of-D rows don't move, anchors and game rows alike."""
    pg, ps, pos, full, sched = nba
    day = 14
    D = pd.Timestamp(T.STARTS[T.SEASON] + dt.timedelta(days=day))
    players = set(full.loc[full.season == T.SEASON, "nba_player_id"])
    _, a1, g1 = asof_rows(pg, ps, pos, sched, day, players, last_day=day + 6)
    pg2 = pg.copy()
    late = (pg2.season == T.SEASON) & (pd.to_datetime(pg2.game_date) >= D)
    for col in ["pts", "reb", "ast", "stl", "blk", "tov", "fg3m", "fgm", "fga", "ftm", "fta", "oreb"]:
        pg2.loc[late, col] = pg2.loc[late, col] * 3 + 1
    pg2.loc[late, "minutes"] = 47.0
    pg2.loc[late, "result"] = pg2.loc[late, "result"].map({"W": "L", "L": "W"})
    pg2 = pg2[~(late & (pg2.nba_player_id == T.FRINGE))]
    sched2 = B.season_schedule(pg2, T.SEASON, T.CONF)
    _, a2, g2 = asof_rows(pg2, ps, pos, sched2, day, players, last_day=day + 6)
    assert len(g1) > len(a1) > 0
    pd.testing.assert_frame_equal(a1.reset_index(drop=True), a2.reset_index(drop=True))
    pd.testing.assert_frame_equal(g1, g2)


def test_a_traded_player_gets_his_new_teams_schedule(nba):
    pg, ps, pos, full, sched = nba
    who, anchors, g = asof_rows(pg, ps, pos, sched, T.TRADE_DAY + 3, {T.TRADED}, last_day=T.TRADE_DAY + 9)
    assert who.team.tolist() == ["BBB"]                      # played for BBB before D
    mine = g[g.nba_player_id == T.TRADED]
    bbb = sched[(sched.team == "BBB") & sched.game_date.between(mine.game_date.min(), mine.game_date.max())]
    assert len(mine) and set(mine.game_id) == set(bbb.game_id) and (mine.team == "BBB").all()
    assert (mine.stint_game_no > 1).all()                    # same BBB stint, not a biased first row


def test_opening_night_rows_and_the_p_play_fallback_flag(nba):
    """Week-1 start: nobody has played; rows exist for everyone with history. Last season's rotation players on the
    same team are head-eligible (P(plays) model); a fringe player's first row is a biased first row (v0 fallback)."""
    from fbb.ml import evaluate as E

    pg, ps, pos, full, sched = nba
    players = set(full.nba_player_id)
    who, anchors, g = asof_rows(pg, ps, pos, sched, 0, players)
    real = anchors[anchors.nba_player_id > 0].set_index("nba_player_id")
    assert set(real.index) == set(who.nba_player_id) and (real.games_played_szn == 0).all()
    fb = E.biased_first_rows(real.reset_index()).set_axis(real.index)
    assert not fb[T.LATE_START] and real.loc[T.LATE_START, "head_eligible"] == 1
    assert fb[T.FRINGE] and real.loc[T.FRINGE, "head_eligible"] == 0
    first = full[(full.season == T.SEASON) & (full.game_date == pd.Timestamp(T.STARTS[T.SEASON]))]
    assert set(first.game_id) <= set(g.game_id)              # tonight's games are game rows


# ------------------------------------------------------------------------------------------------- step B (--final)

def test_final_runs_the_test_season_at_the_preregistered_settings():
    pytest.importorskip("mlflow")       # final() imports fbb.ml.pyfunc; not in the slim install
    calls = []
    out = B.final(3, guard=lambda v, exp: calls.append(("guard", v, exp)),
                  runner=lambda *a, **k: calls.append(("run", a, k)) or {"gate": {"passes": False}})
    assert calls[0] == ("guard", 3, "backtests")
    _, args, kw = calls[1]
    assert args == (2026, 3, None, B.SIMS, B.SEED, B.BOOT, B.STALE_BOOT, None)
    assert (B.SIMS, B.SEED, B.BOOT, B.STALE_BOOT) == (2000, 20261218, 2000, 1000)
    assert kw["log"] is True and kw["final_version"] == 3 and out["gate"]["passes"] is False


def test_final_stops_when_the_guard_refuses():
    pytest.importorskip("mlflow")
    def guard(v, exp):
        raise RuntimeError("refusing to read the test season: dirty")
    with pytest.raises(RuntimeError, match="refusing"):
        B.final(3, guard=guard, runner=lambda *a, **k: pytest.fail("ran the backtest"))


def test_main_final_takes_the_version_only(monkeypatch):
    got = []
    monkeypatch.setattr(B, "final", lambda v: got.append(v))
    B.main(["--final", "--version", "4"])
    assert got == [4]
    for extra in (["--sims", "10"], ["--seed", "1"], ["--boot", "5"], ["--limit", "6"], ["--no-log"],
                  ["--season", "2026"], ["--model-uri", "runs:/x/model"], []):
        argv = ["--final"] + (["--version", "4"] if extra else []) + extra
        with pytest.raises(SystemExit):
            B.main(argv)
    with pytest.raises(SystemExit):
        B.main(["--version", "4"])                                           # no season, no --final
    assert got == [4]


def test_run_refuses_the_test_season_outside_step_b(tmp_path):
    with pytest.raises(ValueError, match="test season"):
        B.run(2026, version=3, log=False, features_dir=tmp_path / "missing")   # raises before reading anything
