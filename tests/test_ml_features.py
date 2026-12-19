"""fbb.ml.features on a small synthetic league: no peeking, stints and their extensions, hand-checked values.

Two seasons, three teams. In the second (main) season:
  player 11  AAA -> BBB on day 12 (traded)            player 13  AAA -> BBB on day 8 -> back to AAA on day 16
  player 12  AAA, out days 5-13, then back            player 20  BBB, out the first 5 days (rotation last season)
  player 30  CCC rotation, out for good from day 20   player 33  CCC fringe (2-10 min), gone from day 20
  player 23  BBB, a 0-minute box score on day 9    player 22  BBB, two absences and a short sit (TWICE_OUT)
"""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from fbb.ml import features as F

SEASON, PREV = 2025, 2024
CONF = {"AAA": "East", "BBB": "East", "CCC": "East"}
STARTS = {PREV: dt.date(2023, 10, 24), SEASON: dt.date(2024, 10, 22)}
BASE = {"AAA": [10, 11, 12, 13], "BBB": [20, 21, 22, 23], "CCC": [30, 31, 32, 33]}
TRADED, TRADE_DAY = 11, 12
ABA, AWAY, BACK = 13, 8, 16
INJURED, OUT_DAYS = 12, range(5, 14)
LATE_START, START_OUT = 20, range(0, 5)
SEASON_ENDING, FRINGE, GONE_FROM = 30, 33, 20
ZERO_MIN = (23, 9)
TWICE = 22                                   # BBB: out, back, a short sit, out again; and out late last season
TWICE_OUT = {PREV: list(range(24, 31)), SEASON: [*range(2, 10), 14, 15, *range(18, 27)]}


def schedule(season):
    """Two of three teams play most days; some days off, so rest and back-to-backs vary."""
    pairs = [("AAA", "BBB"), ("BBB", "CCC"), ("AAA", "CCC")]
    games, day = [], 0
    for i in range(30):
        if i % 4 == 3:
            day += 1                                    # a day with no games
        home, away = pairs[i % 3]
        games.append((f"{season}g{i:03d}", STARTS[season] + dt.timedelta(days=day), home, away))
        day += 1
    return games


def roster(team, day, season):
    if season == PREV:
        return BASE[team]
    on = {p: t for t, ps in BASE.items() for p in ps}
    if day >= TRADE_DAY:
        on[TRADED] = "BBB"
    if AWAY <= day < BACK:
        on[ABA] = "BBB"
    return [p for p, t in on.items() if t == team]


def sits(p, day, season):
    if p == TWICE:
        return day in TWICE_OUT[season]
    if season == PREV:
        return False
    return ((p == INJURED and day in OUT_DAYS) or (p == LATE_START and day in START_OUT)
            or (p in (SEASON_ENDING, FRINGE) and day >= GONE_FROM))


def make_player_games(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for season in (PREV, SEASON):
        for game_id, date, home, away in schedule(season):
            day = (date - STARTS[season]).days
            lines = {}
            for team in (home, away):
                for p in roster(team, day, season):
                    if sits(p, day, season):
                        continue
                    if season == SEASON and (p, day) == ZERO_MIN:
                        minutes = 0.0
                    elif p == FRINGE:
                        minutes = float(rng.integers(2, 10))
                    else:
                        minutes = float(rng.integers(16, 38))
                    on = minutes > 0
                    fga = int(rng.integers(4, 20)) if on else 0
                    fta = int(rng.integers(0, 8)) if on else 0
                    fg3a = int(rng.integers(0, fga + 1)) if on else 0
                    fgm = int(rng.integers(0, fga + 1))
                    ftm = int(rng.integers(0, fta + 1))
                    fg3m = int(rng.integers(0, min(fg3a, fgm) + 1))
                    lines[(team, p)] = dict(
                        season=season, game_id=game_id, game_date=date, nba_player_id=p, espn_player_id=p + 1000,
                        player_name=f"Player {p}", team=team, opponent=away if team == home else home,
                        is_home=team == home, minutes=minutes, pts=2 * fgm + fg3m + ftm,
                        reb=int(rng.integers(0, 12)) if on else 0, oreb=int(rng.integers(0, 3)) if on else 0,
                        ast=int(rng.integers(0, 10)) if on else 0, stl=int(rng.integers(0, 3)) if on else 0,
                        blk=int(rng.integers(0, 3)) if on else 0, tov=int(rng.integers(0, 5)) if on else 0,
                        fg3m=fg3m, fgm=fgm, fga=fga, ftm=ftm, fta=fta)
            pts = {t: sum(r["pts"] for (tm, _), r in lines.items() if tm == t) for t in (home, away)}
            for (team, _), r in lines.items():
                mine, theirs = pts[team], pts[r["opponent"]]
                r["result"] = "W" if mine > theirs or (mine == theirs and team == home) else "L"
                rows.append(r)
    return pd.DataFrame(rows)


def make_player_seasons():
    line = dict(GP=60, MIN=30.0, REB=5.0, AST=3.0, STL=1.0, BLK=0.5, FG3M=1.5, TOV=2.0, FGM=6.0, FGA=12.0,
                FTM=1.5, FTA=2.0)
    players = [p for ps in BASE.values() for p in ps if p != 32]          # 32 has no history at all
    rows = [dict(line, PLAYER_ID=p, PLAYER_NAME=f"Player {p}", season=PREV - 1, AGE=23.0 + p % 10, PTS=10.0)
            for p in players]
    rows += [dict(line, PLAYER_ID=p, PLAYER_NAME=f"Player {p}", season=PREV, AGE=24.0 + p % 10, PTS=15.0)
             for p in players]
    # this season: ages (player 31 missing: the file lags) and stats that must never be read
    rows += [dict(line, PLAYER_ID=p, PLAYER_NAME=f"Player {p}", season=SEASON, AGE=25.0 + p % 10, PTS=99.0)
             for p in players if p != 31]
    return pd.DataFrame(rows)


def make_positions():
    """ESPN ids (nba id + 1000) by season. 31: never listed; 13: PF last season, SG now; 21: not listed this season."""
    pos = ["PG", "SG", "SF", "C"]
    rows = [dict(espn_player_id=p + 1000, season=season, position=pos[p % 4])
            for season in (PREV, SEASON) for ps in BASE.values() for p in ps
            if p != 31 and not (p == 21 and season == SEASON)]
    out = pd.DataFrame(rows)
    out.loc[(out.espn_player_id == 1013) & (out.season == PREV), "position"] = "PF"
    return out


@pytest.fixture(scope="module")
def built():
    return F.build(make_player_games(), make_player_seasons(), make_positions(), CONF)


def player(df, pid, season=SEASON):
    return df[(df.nba_player_id == pid) & (df.season == season)].sort_values("game_date").reset_index(drop=True)


def day_of(date, season=SEASON):
    return (pd.Timestamp(date).date() - STARTS[season]).days


def frame_equal(a, b):
    """Equal values, NaN == NaN."""
    a, b = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
    return np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(np.nan_to_num(a), np.nan_to_num(b))


PAIR_KEYS = ["game_id", "nba_player_id"]
TEAMMATES = list(F.FEATURES["teammates_out"])


@pytest.fixture(scope="module")
def base(built):
    """The default build, sorted as build_pair sorts: the unchanged side of a pair built with default settings."""
    return built.sort_values(PAIR_KEYS).reset_index(drop=True)


def build_pair(changed_pg, ps=None, base=None):
    """(unchanged build, build from changed inputs), both sorted. Pass `base` when the settings are the defaults;
    leave it out when the test patches build settings, so the unchanged side is built under them too."""
    a = base if base is not None else (F.build(make_player_games(), make_player_seasons(), make_positions(), CONF)
                                       .sort_values(PAIR_KEYS).reset_index(drop=True))
    b = (F.build(changed_pg, ps if ps is not None else make_player_seasons(), make_positions(), CONF)
         .sort_values(PAIR_KEYS).reset_index(drop=True))
    return a, b


def game_date(gid):
    return pd.Timestamp(next(d for g, d, _, _ in schedule(SEASON) if g == gid))


# ------------------------------------------------------------------------------------------ leakage

def test_columns_match_the_catalog(built):
    assert list(built.columns) == F.META + F.INPUT_COLUMNS + F.LABELS
    assert not set(F.MAKE_INPUT_COLUMNS) & set(F.FEATURE_COLUMNS)          # make% inputs aren't tree features
    assert "`mk_szn_fga`" in F.catalog_markdown()
    assert len(set(F.FEATURE_COLUMNS)) == len(F.FEATURE_COLUMNS)
    assert set(F.SAME_DAY_FEATURES) <= set(F.FEATURE_COLUMNS)
    assert "| availability | `played_prev` |" in F.catalog_markdown(built)
    assert not built.duplicated(["nba_player_id", "game_date"]).any()      # one game per player per date


def test_no_peeking_at_the_game_itself(monkeypatch):
    """Rewrite one mid-season game's box score: no feature may change for that game or any earlier one."""
    for name, v in (("PLAYIN_SPOTS", 1), ("DIRECT_SPOTS", 1), ("SEASON_GAMES", 20)):
        monkeypatch.setattr(F, name, v)            # a 3-team race small enough for the flags to move
    target = f"{SEASON}g015"
    pg = make_player_games()
    hit = pg.game_id == target
    for col in ["pts", "reb", "ast", "stl", "blk", "tov", "fg3m", "fgm", "fga", "ftm", "fta", "oreb"]:
        pg.loc[hit, col] = pg.loc[hit, col] * 3 + 1
    pg.loc[hit, "minutes"] = pg.loc[hit, "minutes"].where(pg.loc[hit, "minutes"] == 0, 47.0)
    pg.loc[hit, "result"] = pg.loc[hit, "result"].map({"W": "L", "L": "W"})
    a, b = build_pair(pg)
    upto = a.game_date <= game_date(target)
    for col in F.INPUT_COLUMNS:
        assert frame_equal(a.loc[upto, col], b.loc[upto, col]), f"{col} sees game {target}"
    assert not frame_equal(a.loc[a.game_id == target, "pts"], b.loc[b.game_id == target, "pts"])
    assert not frame_equal(a.loc[~upto, "min_avg5"], b.loc[~upto, "min_avg5"])


def test_who_sits_moves_teammates_out_at_the_next_game(base):
    """A rotation player scratched from one game: nothing changes up to and including that game (v7: no same-day
    features); his teammates' out_*_prev go up at their team's next game."""
    target = f"{SEASON}g016"
    pg = make_player_games()
    scratched = 21
    b_pg = pg[~((pg.game_id == target) & (pg.nba_player_id == scratched))]
    assert len(b_pg) == len(pg) - 1
    a, b = build_pair(b_pg, base=base)
    upto = a.game_date <= game_date(target)
    for col in F.INPUT_COLUMNS:
        assert frame_equal(a.loc[upto, col], b.loc[upto, col]), col
    bbb = b[(b.team == "BBB") & (b.game_date > game_date(target))].sort_values("game_date")
    nxt = bbb.game_id.iloc[0]
    mates = (b.game_id == nxt) & (b.team == "BBB") & (b.nba_player_id != scratched)
    for col in TEAMMATES:
        assert (b.loc[mates, col] > a.loc[mates, col]).all(), col
    assert b.loc[(b.game_id == nxt) & (b.nba_player_id == scratched), "out_min_prev"].eq(
        a.loc[(a.game_id == nxt) & (a.nba_player_id == scratched), "out_min_prev"]).all()    # never himself


def test_later_games_dont_change_earlier_rows(base):
    """Whether a row exists must not depend on the future: drop a rotation player's late games."""
    pg = make_player_games()
    cut = STARTS[SEASON] + dt.timedelta(days=18)
    later = (pg.nba_player_id == 21) & (pg.season == SEASON) & (pd.to_datetime(pg.game_date) >= pd.Timestamp(cut))
    a, b = build_pair(pg[~later], base=base)
    before = a.game_date < pd.Timestamp(cut)
    assert len(a) == len(b)                                   # his later games are still rows (played = 0)
    for col in F.META[:-1] + F.INPUT_COLUMNS:                 # all but `extended`, which is about the future
        if col in ("split", "team", "opponent", "player_name", "game_id"):
            assert (a.loc[before, col] == b.loc[before, col]).all(), col
        elif col != "game_date":
            assert frame_equal(a.loc[before, col], b.loc[before, col]), col


def test_only_past_seasons_stats_are_read_from_the_csv(base):
    ps = make_player_seasons()
    now = ps.season == SEASON
    for col in ["GP", "MIN", "PTS", "REB", "AST", "FGM", "FGA", "FTM", "FTA"]:
        ps.loc[now, col] = ps.loc[now, col] * 7 + 3
    a, b = build_pair(make_player_games(), ps, base=base)
    for col in F.INPUT_COLUMNS:
        assert frame_equal(a[col], b[col]), col


# ------------------------------------------------------------------------------------------ stints

def test_missed_games_inside_a_stint(built):
    inj = player(built, INJURED)
    sat = inj[inj.played == 0]
    assert len(sat) > 0 and (sat.minutes == 0).all() and (sat.pts == 0).all() and (sat.extended == 0).all()
    assert (sat.player_name == f"Player {INJURED}").all() and (sat.espn_player_id == INJURED + 1000).all()
    p, day = ZERO_MIN
    zero = player(built, p)
    row = zero[zero.game_date == pd.Timestamp(STARTS[SEASON] + dt.timedelta(days=day))]
    assert row.played.tolist() == [0.0] and row.pts.tolist() == [0.0]


def test_traded_and_traded_back(built):
    tr = player(built, TRADED)
    assert tr[tr.team == "AAA"].game_date.max() < tr[tr.team == "BBB"].game_date.min()
    aba = player(built, ABA)
    assert not aba.duplicated("game_date").any()
    teams = aba.team.tolist()
    runs = [t for i, t in enumerate(teams) if i == 0 or t != teams[i - 1]]
    assert runs == ["AAA", "BBB", "AAA"]
    assert (aba.played == 1).all()                            # no fake missed games for the team he left
    assert aba.stint_game_no.iloc[0] == 1 and (aba.stint_game_no == 1).sum() == 3


def test_tail_extension_for_rotation_players_only(built):
    gone = player(built, SEASON_ENDING)
    ccc_last = max(d for _, d, h, a in schedule(SEASON) if "CCC" in (h, a))
    assert gone.game_date.max() == pd.Timestamp(ccc_last)
    tail = gone[gone.game_date >= pd.Timestamp(STARTS[SEASON] + dt.timedelta(days=GONE_FROM))]
    assert len(tail) > 0 and (tail.played == 0).all() and (tail.extended == 1).all()
    assert tail.missed_streak.tolist() == list(range(len(tail)))
    fringe = player(built, FRINGE)                            # 2-10 minutes: can't tell injured from cut
    assert day_of(fringe.game_date.max()) < GONE_FROM and (fringe.extended == 0).all()


def test_head_extension_for_last_seasons_rotation_player(built):
    late = player(built, LATE_START)
    bbb_first = min(d for _, d, h, a in schedule(SEASON) if "BBB" in (h, a))
    assert late.game_date.min() == pd.Timestamp(bbb_first)
    head = late[late.extended == 1]
    assert len(head) > 0 and (head.played == 0).all() and day_of(head.game_date.max()) < max(START_OUT) + 1
    assert late.stint_game_no.iloc[0] == 1 and late.played.iloc[0] == 0
    # a player new to the league isn't head-extended: his first row is a game he played
    assert player(built, 32).played.iloc[0] == 1 and player(built, 32).extended.sum() == 0


# ------------------------------------------------------------------------------------------ values by hand

def test_availability_by_hand(built):
    inj = player(built, INJURED)
    first_back = inj.index[(inj.played == 1) & (inj.played_prev == 0)][0]
    n_missed = int((inj.loc[:first_back - 1].played == 0).sum())
    assert inj.loc[first_back, "missed_streak"] == n_missed
    assert inj.loc[first_back - 1, "missed_streak"] == n_missed - 1
    last_played = inj.loc[:first_back - 1][inj.loc[:first_back - 1].played == 1].game_date.max()
    assert inj.loc[first_back, "days_since_played"] == (inj.loc[first_back, "game_date"] - last_played).days
    assert inj.loc[first_back, "games_played_szn"] == inj.loc[:first_back - 1].played.sum()
    assert inj.loc[first_back, "played_share_l10"] == pytest.approx(inj.loc[first_back - 10:first_back - 1].played.mean())
    assert inj.loc[first_back, "played_share_szn"] == pytest.approx(inj.loc[:first_back - 1].played.mean())
    assert np.isnan(inj.loc[0, "played_prev"]) and inj.loc[0, "missed_streak"] == 0


def test_minutes_and_rates_by_hand(built):
    inj = player(built, INJURED)
    for i in (3, len(inj) - 1):
        before = inj.loc[:i - 1]
        played = before[before.played == 1]
        assert inj.loc[i, "min_avg3"] == pytest.approx(played.minutes.tail(3).mean())
        assert inj.loc[i, "min_last"] == pytest.approx(played.minutes.iloc[-1])
        assert inj.loc[i, "min_szn"] == pytest.approx(played.minutes.mean())
        assert inj.loc[i, "min_ewm"] == pytest.approx(played.minutes.ewm(halflife=F.EWM_HALFLIFE).mean().iloc[-1])
        assert inj.loc[i, "pts_p36_l10"] == pytest.approx(played.pts.tail(10).sum() / played.minutes.tail(10).sum() * 36)
        assert inj.loc[i, "reb_p36_szn"] == pytest.approx(played.reb.sum() / played.minutes.sum() * 36)
    assert inj.loc[[0], list(F.FEATURES["minutes"])].isna().all(axis=None)   # nothing known before game 1


def test_windows_reset_at_the_season_boundary(built):
    p = player(built, 21)
    assert p.loc[[0], list(F.FEATURES["minutes"]) + ["played_prev"]].isna().all(axis=None)
    assert p.loc[0, "games_played_szn"] == 0
    assert player(built, 21, PREV).played.sum() > 0           # he did play last season


def test_fresh_absences_at_the_previous_game(built):
    """out_min_prev / out_shots_prev at a team game = the fresh absentees of the team's previous game, by hand."""
    inj = player(built, INJURED)
    games = built[built.team == "AAA"].drop_duplicates("game_id").sort_values("game_date")
    nxt = dict(zip(games.game_id.iloc[:-1], games.game_id.iloc[1:]))
    out = inj[(inj.played == 0) & (inj.extended == 0) & inj.game_id.isin(list(nxt))]
    shots = {}
    for _, me in out.iterrows():
        others = built[(built.game_id == me.game_id) & (built.team == "AAA") & (built.nba_player_id != INJURED)
                       & (built.played == 0)]
        assert len(others) == 0                               # he's the only one out on those nights
        mates = built[(built.game_id == nxt[me.game_id]) & (built.team == "AAA") & (built.nba_player_id != INJURED)]
        fresh = me.missed_streak < F.FRESH_ABSENCE
        expect = me.min_ewm if fresh else 0.0
        assert np.allclose(mates.out_min_prev, expect), (me.missed_streak, mates.out_min_prev.tolist())
        before = inj[(inj.game_date < me.game_date) & (inj.played == 1)]
        if fresh:                                             # shot volume: ewm of FGA + 0.44 ewm of FTA, played games
            ew = lambda c: before[c].ewm(halflife=F.EWM_HALFLIFE).mean().iloc[-1]  # noqa: E731
            shots[me.game_id] = True
            assert np.allclose(mates.out_shots_prev, ew("fga") + 0.44 * ew("fta"))
        me_next = inj[inj.game_id == nxt[me.game_id]]
        assert (me_next.out_min_prev == 0).all()              # never counts himself
    assert (out.missed_streak >= F.FRESH_ABSENCE).any() and shots    # both parts of the absence were checked
    first = built.groupby(["team", "season"]).game_date.transform("min") == built.game_date
    assert (built.loc[first, TEAMMATES] == 0).all(axis=None)          # a team's first game: no previous game


def test_schedule_by_hand(built):
    games = pd.DataFrame(schedule(SEASON), columns=["game_id", "date", "home", "away"])
    aaa = games[(games.home == "AAA") | (games.away == "AAA")].reset_index(drop=True)
    rows = built[built.team == "AAA"].drop_duplicates("game_id").set_index("game_id")
    for i in range(1, len(aaa)):
        g, d = aaa.loc[i, "game_id"], aaa.loc[i, "date"]
        assert rows.loc[g, "days_rest"] == (d - aaa.loc[i - 1, "date"]).days
        assert rows.loc[g, "is_b2b"] == float((d - aaa.loc[i - 1, "date"]).days == 1)
        recent = aaa[(aaa.date < d) & (aaa.date >= d - dt.timedelta(days=7))]
        assert rows.loc[g, "team_games_last7"] == len(recent)
        assert rows.loc[g, "team_game_no"] == i + 1
    assert np.isnan(rows.loc[aaa.loc[0, "game_id"], "team_win_pct"])


def test_opponent_features_by_hand(built):
    pg = make_player_games()
    pg = pg[pg.season == SEASON]
    team = pg.groupby(["game_id", "team"]).agg(date=("game_date", "first"), opp=("opponent", "first"),
                                                 pts=("pts", "sum"), fga=("fga", "sum"), oreb=("oreb", "sum"),
                                                 tov=("tov", "sum"), fta=("fta", "sum"), minutes=("minutes", "sum"))
    team = team.reset_index()
    team["poss"] = team.fga - team.oreb + team.tov + 0.44 * team.fta
    both = team.merge(team[["game_id", "team", "pts", "poss", "tov"]], left_on=["game_id", "opp"],
                      right_on=["game_id", "team"], suffixes=("", "_o"))
    both["pace"] = (both.poss + both.poss_o) / 2 * 240 / both.minutes
    target = f"{SEASON}g020"
    row = built[(built.game_id == target)].iloc[0]
    opp_games = both[(both.team == row.opponent) & (both.date < game_date(target).date())]
    assert row.opp_allowed_pts == pytest.approx(opp_games.pts_o.mean())     # what teams scored against them
    assert row.opp_forced_tov == pytest.approx(opp_games.tov_o.mean())
    assert row.opp_own_tov == pytest.approx(opp_games.tov.mean())
    assert row.opp_pace == pytest.approx(opp_games.pace.mean())
    my_games = both[(both.team == row.team) & (both.date < game_date(target).date())]
    assert row.team_win_pct == pytest.approx((my_games.pts > my_games.pts_o).mean())


def test_prior_season_age_and_shrunk_shooting(built):
    p10 = player(built, 10)
    assert (p10.prior_gp == 60).all() and p10.prior_pts_p36.iloc[0] == pytest.approx(15 / 30 * 36)
    assert player(built, 10, PREV).prior_pts_p36.iloc[0] == pytest.approx(10 / 30 * 36)   # season - 1, not - 2
    assert (p10.age == 25).all()                          # this season's row
    assert (player(built, 31).age == 26).all()            # no row this season: 25 last season + 1
    assert player(built, 32).prior_gp.isna().all() and player(built, 32).age.isna().all()
    last = make_player_games()
    last = last[(last.nba_player_id == 10) & (last.season == PREV)]        # last season's box scores, not the file
    k = F.LEAGUE_PRIOR_ATTEMPTS
    prior_fg = (last.fgm.sum() + k * F.LEAGUE_FG) / (last.fga.sum() + k)
    assert p10.fg_pct_shrunk.iloc[0] == pytest.approx(prior_fg)       # no games yet: all prior
    prior_ft = (last.ftm.sum() + k * F.LEAGUE_FT) / (last.fta.sum() + k)
    assert p10.ft_pct_shrunk.iloc[0] == pytest.approx(prior_ft)
    # a season with no box scores loaded falls back to the file's per-game line
    first = player(built, 10, PREV)
    assert first.fg_pct_shrunk.iloc[0] == pytest.approx((6 * 60 + k * F.LEAGUE_FG) / (12 * 60 + k))
    played = p10.iloc[:10][p10.iloc[:10].played == 1]
    want = (played.fgm.sum() + F.FG_PRIOR_ATTEMPTS * prior_fg) / (played.fga.sum() + F.FG_PRIOR_ATTEMPTS)
    assert p10.iloc[10].fg_pct_shrunk == pytest.approx(want)


def test_splits_and_summary(built):
    assert set(built[built.season == SEASON].split) == {"valid"}
    assert set(built[built.season == PREV].split) == {"train"}
    s = F.summary(built)
    assert s["rows"] == len(built) and s["played_rows"] + s["missed_rows"] == len(built)
    assert s["extended_rows"] == built.extended.sum() > 0


# ------------------------------------------------------------------------------------------ v3: return, role

def test_return_from_an_absence_by_hand(built):
    inj = player(built, INJURED)
    first_back = inj.index[(inj.played == 1) & (inj.played_prev == 0)][0]
    n_missed = int(inj.loc[first_back, "missed_streak"])
    assert n_missed >= F.RETURN_MIN_ABSENCE
    before = inj.loc[:first_back - 1]
    assert before[before.missed_streak < F.RETURN_MIN_ABSENCE].games_since_return.isna().all()   # none yet
    still_out = inj.loc[:first_back][inj.loc[:first_back].missed_streak >= F.RETURN_MIN_ABSENCE]
    assert (still_out.games_since_return == 0).all()                    # out, or back tonight: same before tip
    assert (still_out.return_absence_len == still_out.missed_streak).all()
    after = inj.loc[first_back + 1:]
    expect = np.minimum(inj.loc[first_back:].played.cumsum().shift(1).loc[after.index], F.RETURN_WINDOW)
    assert (after.games_since_return.to_numpy() == expect.to_numpy()).all()
    assert (after.return_absence_len == n_missed).all()
    assert after.games_since_return.iloc[0] == 1 and after.games_since_return.max() == F.RETURN_WINDOW


def expected_return(rows):
    """games_since_return / return_absence_len by a plain loop over one player-season's rows."""
    out, count, length = [], None, None
    for r in rows.itertuples():
        absent = r.missed_streak >= F.RETURN_MIN_ABSENCE and (np.isnan(r.min_ewm) or r.min_ewm >= F.ROTATION_MIN)
        out.append((0.0, r.missed_streak) if absent else
                   (min(count, F.RETURN_WINDOW) if count else np.nan, length if count else np.nan))
        if r.played == 1:
            if absent:
                count, length = 1, r.missed_streak
            elif count:
                count += 1
    return pd.DataFrame(out, columns=["games_since_return", "return_absence_len"], index=rows.index)


def test_return_matches_a_plain_loop(built):
    for _, rows in built.sort_values("game_date").groupby(["nba_player_id", "season"]):
        want = expected_return(rows)
        for col in want:
            assert frame_equal(rows[col], want[col]), (rows.nba_player_id.iloc[0], rows.season.iloc[0], col)
    tw = player(built, TWICE)
    g = tw.games_since_return
    assert g.isna().iloc[0] and (g == 0).any() and (g > 0).any()
    resets = (g == 0) & (g.shift(1) > 0)                              # a second absence starts over
    assert resets.any()
    lens = tw.loc[g == 1, "return_absence_len"]
    assert lens.nunique() == 2                                        # each return keeps its own length
    short = (tw.played == 0) & (tw.missed_streak.between(1, F.RETURN_MIN_ABSENCE - 1)) & (g > 0)
    assert short.any()                                                # a 1-2 game sit doesn't reset the count
    prev = player(built, TWICE, PREV)
    assert (prev.games_since_return.dropna() > 0).any()               # he came back last season...
    assert g.iloc[:2].isna().all()                                    # ...which doesn't carry into this one


def test_deep_bench_sits_are_not_returns(built):
    fringe = player(built, FRINGE)
    assert fringe.games_since_return.isna().all()                     # 2-10 minutes: below ROTATION_MIN


def test_no_return_without_a_long_absence(built):
    assert player(built, 10).games_since_return.isna().all()            # never missed a game
    zero = player(built, ZERO_MIN[0])                                   # one 0-minute game isn't an absence
    assert zero.games_since_return.isna().all() and zero.return_absence_len.isna().all()
    late = player(built, LATE_START)                                    # out on opening night counts
    assert late.index[late.played == 1][0] >= F.RETURN_MIN_ABSENCE
    first = late.index[late.played == 1][0]
    assert late.loc[first, "games_since_return"] == 0
    assert late.loc[first, "return_absence_len"] == first and late.loc[first + 1, "games_since_return"] == 1


def test_usage_by_hand(built):
    pg = make_player_games()
    pg = pg[pg.season == SEASON]
    team = pg.groupby(["game_id", "team"]).apply(
        lambda g: pd.Series({"use": (g.fga + 0.44 * g.fta + g.tov).sum(), "min": g.minutes.sum()}),
        include_groups=False).reset_index()
    p = player(built, 21)
    i = 15
    played = p.loc[:i - 1][p.loc[:i - 1].played == 1].merge(team, on=["game_id", "team"])
    use = played.fga + 0.44 * played.fta + played.tov
    floor = played.minutes * played.use / (played["min"] / 5)
    assert p.loc[i, "usage_szn"] == pytest.approx(use.sum() / floor.sum())
    assert p.loc[i, "usage_l10"] == pytest.approx(use.tail(10).sum() / floor.tail(10).sum())
    assert 0 < p.loc[i, "usage_l10"] < 1 and np.isnan(p.loc[0, "usage_l10"])


def test_position(built):
    assert (player(built, 10).position == F.POSITIONS["SF"]).all()      # 10 % 4 = 2 -> SF
    assert (player(built, 23).position == F.POSITIONS["C"]).all()
    assert player(built, 31).position.isna().all()                      # no ESPN position
    assert (player(built, 13, PREV).position == F.POSITIONS["PF"]).all()  # that season's, not today's
    assert (player(built, 13).position == F.POSITIONS["SG"]).all()
    assert (player(built, 21).position == F.POSITIONS["SG"]).all()      # missing season: nearest earlier one
    no_pos = F.build(make_player_games(), make_player_seasons(), conferences=CONF)
    assert no_pos.position.isna().all()


def test_a_season_without_a_player_pool_is_an_error():
    pos = make_positions()
    with pytest.raises(ValueError, match=r"no ESPN player pool .*\[2025\]"):
        F.build(make_player_games(), make_player_seasons(), pos[pos.season != SEASON], CONF)


def test_positions_asof_reports_the_current_pool():
    pos = make_positions().assign(fetched_at=pd.Timestamp("2024-12-01 03:00", tz="UTC"))
    assert F.positions_asof(pos, SEASON).startswith("2024-12-01T03:00")
    assert F.positions_asof(pos, 2030) == "none" and F.positions_asof(None) == "unknown"


# ------------------------------------------------------------------------------------------ make% inputs

def test_make_history_is_as_of_before_the_game(built):
    """Tonight's game excluded, reset at the season boundary; the first game has 0 this season and last season's
    totals (box scores when that season is loaded, else the file's per-game line x GP)."""
    pg = make_player_games()
    for pid in (10, 12, 22):
        p = player(built, pid)
        last = pg[(pg.nba_player_id == pid) & (pg.season == PREV)]
        for c in F.MAKE_BOX:
            assert p.loc[0, f"mk_szn_{c}"] == 0                                    # season opener: nothing yet
            assert (p[f"mk_szn_{c}"] == p[c].cumsum() - p[c]).all()               # earlier rows only, missed = 0
            assert (p[f"mk_prev_{c}"] == last[c].sum()).all()                      # last season's box-score total
        first = player(built, pid, PREV)                                           # no earlier logs: the file
        assert (first.mk_prev_fgm == 6.0 * 60).all() and (first.mk_prev_fta == 2.0 * 60).all()
        assert first.loc[0, "mk_szn_fga"] == 0 and first.mk_szn_fga.iloc[-1] > 0
    assert player(built, 32, PREV).mk_prev_fga.isna().all()                       # no history anywhere: blank
    assert (player(built, 32).mk_prev_fga == pg[(pg.nba_player_id == 32) & (pg.season == PREV)].fga.sum()).all()


def test_make_history_agrees_with_the_shrunk_pct(built):
    """fg/ft_pct_shrunk use the same running totals: backing last season's % out of them with mk_szn_* gives one
    value per player-season (a lag or a missing game would make it drift)."""
    for pct, m, a, k in (("fg_pct_shrunk", "fgm", "fga", F.FG_PRIOR_ATTEMPTS),
                         ("ft_pct_shrunk", "ftm", "fta", F.FT_PRIOR_ATTEMPTS)):
        prior = (built[pct] * (built[f"mk_szn_{a}"] + k) - built[f"mk_szn_{m}"]) / k
        spread = prior.groupby([built.nba_player_id, built.season]).transform(lambda x: x.max() - x.min())
        assert (spread < 1e-9).all(), pct


def test_make_history_travels_with_the_rows(built):
    """The bug v6 fixes: the columns come from the whole history, so the later rows alone (what serving scores)
    carry the same values as in the full table, and a rebuild from those rows alone would not."""
    late = built[built.game_date >= game_date(f"{SEASON}g020")]
    full = built.set_index(PAIR_KEYS).loc[late.set_index(PAIR_KEYS).index, F.MAKE_INPUT_COLUMNS]
    pd.testing.assert_frame_equal(late.set_index(PAIR_KEYS)[F.MAKE_INPUT_COLUMNS], full)
    assert (late.mk_szn_fga > 0).mean() > 0.9
    rebuilt = F.add_make_history(late.drop(columns=F.MAKE_INPUT_COLUMNS), make_player_seasons())
    assert not frame_equal(rebuilt.mk_szn_fga, late.mk_szn_fga)          # earlier rows missing: wrong, hence v6


# ------------------------------------------------------------------------------------------ playoff race

def expected_race(pg, season, spots, direct, season_games):
    """Standings before each team game, by a plain loop over earlier dates (one conference)."""
    games = (pg[pg.season == season].groupby(["game_id", "team"], as_index=False)
             .agg(date=("game_date", "first"), result=("result", "first")))
    teams = sorted(games.team.unique())
    out = {}
    for _, g in games.iterrows():
        before = games[games.date < g.date]
        w = {t: int((before[before.team == t].result == "W").sum()) for t in teams}
        n = {t: int((before.team == t).sum()) for t in teams}
        lost = {t: n[t] - w[t] for t in teams}
        pct = {t: w[t] / n[t] if n[t] else np.nan for t in teams}
        order = sorted(teams, key=lambda t: (-(pct[t] if n[t] else -1.0), -(w[t] - lost[t])))
        me = g.team
        known = [pct[t] for t in teams if n[t]]
        rank = 1 + sum(p > pct[me] for p in known) if n[me] else np.nan
        if not n[me]:
            margin = np.nan
        elif order.index(me) < spots:
            o = order[spots]
            margin = ((w[me] - w[o]) + (lost[o] - lost[me])) / 2
        else:
            o = order[spots - 1]
            margin = -((w[o] - w[me]) + (lost[me] - lost[o])) / 2
        left = {t: season_games - n[t] for t in teams}
        rivals = [t for t in teams if t != me]
        out[(g.game_id, me)] = (rank, margin,
                                float(sum(w[t] > w[me] + left[me] for t in rivals) >= spots),
                                float(sum(w[t] + left[t] >= w[me] for t in rivals) <= direct - 1))
    return out


def test_race_matches_a_plain_loop(monkeypatch):
    # three made-up teams race in one conference ("", not in CONFERENCES): 1 play-in spot, 1 direct, 20 games
    monkeypatch.setattr(F, "PLAYIN_SPOTS", 1)
    monkeypatch.setattr(F, "DIRECT_SPOTS", 1)
    monkeypatch.setattr(F, "SEASON_GAMES", 20)
    pg = make_player_games()
    df = F.build(pg, make_player_seasons(), make_positions(), CONF)
    want = expected_race(pg, SEASON, spots=1, direct=1, season_games=20)
    got = df[df.season == SEASON].drop_duplicates(["game_id", "team"])
    assert len(got) == len(want)
    cols = ["conf_rank", "playin_margin", "eliminated", "clinched_top6"]
    for _, r in got.iterrows():
        assert frame_equal(r[cols].astype(float), pd.Series(want[(r.game_id, r.team)], dtype=float)), r.game_id
    late = got[got.game_date == got.game_date.max()]
    assert late.eliminated.sum() + late.clinched_top6.sum() > 0      # the race is decided by the last day


def test_race_ignores_games_earlier_the_same_day():
    day1, day2 = pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-02")
    tg = pd.DataFrame({"season": 2025, "team": ["BOS", "NYK", "BOS", "MIA", "NYK", "MIA"],
                       "game_date": [day1, day1, day2, day2, day2, day2],
                       "win": [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]})
    r = F.race(tg).set_index(["team", "game_date"])
    assert np.isnan(r.loc[("BOS", day1), "conf_rank"])                  # nobody has played yet
    assert r.loc[("BOS", day2), "conf_rank"] == 1 and r.loc[("NYK", day2), "conf_rank"] == 2
    assert np.isnan(r.loc[("MIA", day2), "conf_rank"])                  # MIA's first game; day-2 results unseen


def test_unknown_team_is_an_error():
    tg = pd.DataFrame({"season": 2025, "team": ["BOS", "XYZ"], "game_date": pd.Timestamp("2025-01-01"),
                       "win": [1.0, 0.0]})
    with pytest.raises(ValueError, match="XYZ"):
        F.race(tg)


def test_conferences_cover_the_league():
    assert sorted(set(F.CONFERENCES.values())) == ["East", "West"]
    assert sum(v == "East" for v in F.CONFERENCES.values()) == 15 == sum(v == "West" for v in F.CONFERENCES.values())
    assert {"PHI", "PHX", "BKN", "NOP"} <= set(F.CONFERENCES)          # stats.nba.com codes, not ESPN's PHL/PHO


def test_race_by_hand(monkeypatch):
    """Four East teams, 1 play-in spot, 2 direct spots, 4-game season; a West pair plays the same days.
    Going into day 4: BOS 3-0, PHI 1-1, MIA 1-2, NYK 0-2 (games left 1, 2, 1, 2)."""
    monkeypatch.setattr(F, "PLAYIN_SPOTS", 1)
    monkeypatch.setattr(F, "DIRECT_SPOTS", 2)
    monkeypatch.setattr(F, "SEASON_GAMES", 4)
    days = pd.date_range("2025-01-01", periods=4)
    east = [(0, "BOS", "NYK"), (0, "PHI", "MIA"), (1, "BOS", "PHI"), (1, "MIA", "NYK"), (2, "BOS", "MIA"),
            (3, "BOS", "NYK"), (3, "MIA", "PHI")]                       # (day, winner, loser)
    west = [(d, "DEN", "LAL") for d in range(4)]

    def tg(games):
        return pd.DataFrame([{"season": 2025, "team": t, "game_date": days[d], "win": float(t == w)}
                             for d, w, l in games for t in (w, l)])

    both = F.race(tg(east + west)).set_index(["team", "game_date"])
    day4 = both.xs(days[3], level="game_date")
    assert day4.loc[["BOS", "PHI", "MIA", "NYK"], "conf_rank"].tolist() == [1, 2, 3, 4]
    # BOS is 1.5 games ahead of PHI (11th place's stand-in); the others trail BOS
    assert day4.loc[["BOS", "PHI", "MIA", "NYK"], "playin_margin"].tolist() == [1.5, -1.5, -2.0, -2.5]
    # MIA and NYK can't reach 3 wins; PHI can tie BOS at 3, and a tie keeps it alive
    assert day4.loc[["BOS", "PHI", "MIA", "NYK"], "eliminated"].tolist() == [0, 0, 1, 1]
    # only PHI can still reach BOS's 3 wins, so BOS is sure of a top-2 place; nobody else is
    assert day4.loc[["BOS", "PHI", "MIA", "NYK"], "clinched_top6"].tolist() == [1, 0, 0, 0]
    assert day4.loc["DEN", "conf_rank"] == 1 and day4.loc["LAL", "conf_rank"] == 2     # its own conference
    east_only = F.race(tg(east)).set_index(["team", "game_date"])
    assert frame_equal(both.loc[east_only.index], east_only)                          # West doesn't leak in


def test_rotation_cutoff_is_a_build_setting(built):
    """rotation_min: default = ROTATION_MIN; a cutoff nobody reaches drops every extension.
    fresh_min moves only the teammates-out group."""
    args = (make_player_games(), make_player_seasons(), make_positions(), CONF)
    pd.testing.assert_frame_equal(F.build(*args, rotation_min=F.ROTATION_MIN), built)
    none = F.build(*args, rotation_min=100)
    assert none.extended.sum() == 0 and built.extended.sum() > 0 and len(none) < len(built)
    fresh = F.build(*args, fresh_min=100)
    same = [c for c in fresh.columns if c not in TEAMMATES]
    pd.testing.assert_frame_equal(fresh[same], built[same])
    assert (fresh[TEAMMATES] == 0).all().all() and (built["out_min_prev"] > 0).any()
    assert F.build_suffix(F.ROTATION_MIN, F.ROTATION_MIN) == ""
    assert F.build_suffix(10, 10) == " rot10" and F.build_suffix(15, 10) == " fresh10"
    assert F.build_suffix(10, 15) == " rot10 fresh15"
