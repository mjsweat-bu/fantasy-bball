"""analysis/league_state.py (the dashboard's League page). Offline: a small made-up league, no database."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import league_state as ls  # noqa: E402

TEAM_COLS = ["season", "team_id", "team_name", "abbrev", "wins", "losses", "ties", "playoff_seed", "final_rank",
             "acquisitions", "trades", "faab_spent", "member_id", "is_primary", "display_name"]
MATCH_COLS = ["season", "matchup_id", "matchup_period", "is_playoff", "home_team_id", "away_team_id", "home_points",
              "away_points", "home_cat_wins", "away_cat_wins", "cat_ties", "winner", "days"]


def seasons():
    return pd.DataFrame([
        {"season": 2025, "scoring_type": "H2H_POINTS", "num_teams": 4, "regular_season_matchups": 2, "playoff_teams": 2,
         "current_matchup_period": 3, "fetched_at": pd.Timestamp("2025-04-01T12:00Z")},
        {"season": 2026, "scoring_type": "H2H_MOST_CATEGORIES", "num_teams": 4, "regular_season_matchups": 3,
         "playoff_teams": 2, "current_matchup_period": 3, "fetched_at": pd.Timestamp("2026-01-05T03:00Z")},
    ])


def teams():
    """Made-up managers. Between seasons Ann moves from team 1 to team 3 and Cid the other way; Dee leaves and Fay
    takes team 4; team 2 gains a co-owner (Eve) in 2026."""
    t = [
        (2025, 1, "Ann's Aces", "AA", 2, 0, 0, 1, 2, 10, 1, 0, "{A}", True, "Ann"),
        (2025, 2, "Bo Knows", "BK", 0, 1, 1, 3, 3, 5, 0, 0, "{B}", True, "Bo"),
        (2025, 3, "Cid City", "CC", 0, 2, 0, 4, 4, 2, 0, 0, "{C}", True, "Cid"),
        (2025, 4, "Dee Fense ", "DF", 1, 0, 1, 2, 1, 7, 2, 0, "{D}", True, "Dee"),
        (2026, 1, "Cid City", "CC", 0, 1, 0, 4, None, 3, 0, 0, "{C}", True, "Cid"),
        (2026, 2, "Bo Knows", "BK", 1, 1, 0, 2, None, 4, 1, 0, "{B}", True, "Bo"),
        (2026, 2, "Bo Knows", "BK", 1, 1, 0, 2, None, 4, 1, 0, "{E}", False, "Eve"),
        (2026, 3, "Ann Again", "AN", 1, 1, 0, 1, None, 6, 0, 0, "{A}", True, "Ann"),
        (2026, 4, "Fay Play", "FP", 1, 0, 0, 3, None, 1, 3, 0, "{F}", True, "Fay"),
    ]
    return pd.DataFrame(t, columns=TEAM_COLS)


def matchups():
    m = [
        # 2025, points: two regular weeks, then the final (1 v 4) and a consolation game (2 v 3)
        (2025, 1, 1, False, 1, 2, 100, 90, 0, 0, 0, "HOME", 6),
        (2025, 2, 1, False, 3, 4, 80, 95, 0, 0, 0, "AWAY", 6),
        (2025, 3, 2, False, 1, 3, 110, 70, 0, 0, 0, "HOME", 7),
        (2025, 4, 2, False, 2, 4, 88, 88, 0, 0, 0, "TIE", 7),
        (2025, 5, 3, True, 1, 4, 99, 101, 0, 0, 0, "AWAY", 14),
        (2025, 6, 3, True, 2, 3, 90, 80, 0, 0, 0, "HOME", 14),
        # 2026, categories: week 2 has a 0-0-9 week with no stats (void), week 3 is being played
        (2026, 1, 1, False, 3, 1, 0, 0, 6, 3, 0, "HOME", 7),
        (2026, 2, 1, False, 2, 4, 0, 0, 0, 9, 0, "AWAY", 7),
        (2026, 3, 2, False, 3, 2, 0, 0, 4, 5, 0, "AWAY", 7),
        (2026, 4, 2, False, 1, 4, 0, 0, 0, 0, 9, "TIE", 7),
        (2026, 5, 3, False, 3, 4, 0, 0, 2, 1, 0, "UNDECIDED", 7),
        (2026, 6, 3, False, 1, 2, 0, 0, 1, 1, 0, "UNDECIDED", 7),
    ]
    return pd.DataFrame(m, columns=MATCH_COLS)


def cat_row(season, mid, period, team, pts, reb=40, ast=20, tpm=10, stl=8, blk=5, to=12, fgm=40, fga=90, ftm=15, fta=20):
    return {"season": season, "matchup_id": mid, "matchup_period": period, "team_id": team, "PTS": pts, "REB": reb,
            "AST": ast, "3PM": tpm, "STL": stl, "BLK": blk, "TO": to, "FGM": fgm, "FGA": fga, "FTM": ftm, "FTA": fta}


def cats():
    return pd.DataFrame([
        cat_row(2026, 1, 1, 3, 500, reb=50, to=10), cat_row(2026, 1, 1, 1, 450, reb=45, to=14),
        cat_row(2026, 2, 1, 2, 300, reb=20, ast=10, tpm=3, stl=2, blk=1, to=30, fgm=30, fga=90, ftm=5, fta=10),
        cat_row(2026, 2, 1, 4, 600, reb=60, ast=30, tpm=20, stl=12, blk=9, to=8, fgm=50, fga=90, ftm=18, fta=20),
        cat_row(2026, 3, 2, 3, 500, fgm=45, fga=90), cat_row(2026, 3, 2, 2, 501, ast=25, fgm=44, fga=90),
        cat_row(2026, 4, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), cat_row(2026, 4, 2, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        cat_row(2026, 5, 3, 3, 100), cat_row(2026, 5, 3, 4, 90),
    ])


def bench():
    return pd.DataFrame([
        {"season": 2026, "matchup_id": 3, "matchup_period": 2, "team_id": 3, "opponent_id": 2, "result": "L",
         "games_left_on_bench": 2, "wins_with_bench": 5, "losses_with_bench": 4},
        {"season": 2026, "matchup_id": 1, "matchup_period": 1, "team_id": 1, "opponent_id": 3, "result": "L",
         "games_left_on_bench": 1, "wins_with_bench": 3, "losses_with_bench": 6},
    ])


def owners():
    o = ls.team_managers(teams())
    o["manager"] = o.member_id.map(ls.manager_ids(o))
    return o


def games(m=None):
    o = owners()
    seeds = {(r.season, r.team_id): r.playoff_seed for r in o.itertuples()}
    return ls.team_games(ls.classify(matchups() if m is None else m, seasons(), seeds), o)


# ---------------------------------------------------------------- managers
def test_team_managers_follow_the_primary_owner_across_team_ids():
    o = owners().set_index(["season", "team_id"])
    assert o.loc[(2025, 1), "member_id"] == o.loc[(2026, 3), "member_id"] == "{A}"
    assert o.loc[(2025, 3), "member_id"] == o.loc[(2026, 1), "member_id"] == "{C}"
    assert o.loc[(2026, 2), "member_id"] == "{B}" and o.loc[(2026, 2), "co_owners"] == ["Eve"]
    assert o.loc[(2025, 4), "team_name"] == "Dee Fense"                # stray whitespace trimmed
    ids = ls.manager_ids(owners())
    assert sorted(ids) == ["{A}", "{B}", "{C}", "{D}", "{F}"]          # the co-owner gets no record of her own
    assert ids["{F}"] == 5                                             # newest manager last


def test_team_managers_without_a_primary_or_any_owner():
    t = pd.DataFrame([
        (2026, 1, "Shared", "SH", 0, 0, 0, 1, None, 0, 0, 0, "{X}", False, "Xi"),
        (2026, 1, "Shared", "SH", 0, 0, 0, 1, None, 0, 0, 0, "{Y}", False, "Yu"),
        (2026, 2, "Orphan", "OR", 0, 0, 0, 2, None, 0, 0, 0, None, False, None),
    ], columns=TEAM_COLS)
    o = ls.team_managers(t).set_index("team_id")
    assert o.loc[1, "member_id"] == "{X}" and o.loc[1, "co_owners"] == ["Yu"]
    assert o.loc[2, "member_id"] == "team:2026:2" and pd.isna(o.loc[2, "manager_name"])


# ---------------------------------------------------------------- games
def test_classify_byes_voids_bracket_and_live_weeks():
    m = matchups()
    m = pd.concat([m, pd.DataFrame([(2025, 7, 3, True, 9, None, 0, None, 0, None, 0, "UNDECIDED", 14)], columns=MATCH_COLS)],
                  ignore_index=True)
    seeds = {(r.season, r.team_id): r.playoff_seed for r in owners().itertuples()}
    c = ls.classify(m, seasons(), seeds).set_index(["season", "matchup_id"])
    assert c.loc[(2025, 5), "stage"] == "playoff"            # seeds 1 and 2: the final
    assert c.loc[(2025, 6), "stage"] == "consolation"        # seeds 3 and 4
    assert c.loc[(2025, 1), ["stage", "status"]].tolist() == ["regular", "final"]
    assert c.loc[(2025, 7), "status"] == "bye"
    assert c.loc[(2026, 4), "status"] == "void"              # 0-0-9: neither side had stats
    assert c.loc[(2026, 5), "status"] == "live"


def test_bracket_tie_knocks_out_the_worse_seed():
    s = pd.DataFrame([{"season": 2030, "scoring_type": "H2H_MOST_CATEGORIES", "num_teams": 4, "regular_season_matchups": 1,
                       "playoff_teams": 4, "current_matchup_period": 3, "fetched_at": None}])
    rows = [(2030, 1, 2, True, 1, 4, 0, 0, 4, 4, 1, "TIE", 7), (2030, 2, 2, True, 2, 3, 0, 0, 5, 4, 0, "HOME", 7),
            (2030, 3, 3, True, 4, 2, 0, 0, 5, 4, 0, "HOME", 7), (2030, 4, 3, True, 1, 3, 0, 0, 5, 4, 0, "HOME", 7)]
    seeds = {(2030, t): t for t in range(1, 5)}
    c = ls.classify(pd.DataFrame(rows, columns=MATCH_COLS), s, seeds).set_index("matchup_id").stage
    assert c[1] == "playoff" and c[2] == "playoff"
    assert c[3] == "consolation"                          # seed 4 tied seed 1 and is out
    assert c[4] == "consolation"                          # seed 3 lost


def test_bracket_knocks_out_playoff_losers():
    """6 seeds, 1 and 2 on byes; a round-1 loser's next playoff-week game is consolation."""
    s = pd.DataFrame([{"season": 2030, "scoring_type": "H2H_MOST_CATEGORIES", "num_teams": 8, "regular_season_matchups": 1,
                       "playoff_teams": 6, "current_matchup_period": 4, "fetched_at": None}])
    rows = [(2030, 1, 2, True, 3, 6, 0, 0, 5, 4, 0, "AWAY", 7), (2030, 2, 2, True, 4, 5, 0, 0, 5, 4, 0, "HOME", 7),
            (2030, 3, 2, True, 7, 8, 0, 0, 5, 4, 0, "HOME", 7),
            (2030, 4, 3, True, 1, 6, 0, 0, 5, 4, 0, "HOME", 7), (2030, 5, 3, True, 2, 4, 0, 0, 4, 5, 0, "AWAY", 7),
            (2030, 6, 3, True, 3, 5, 0, 0, 5, 4, 0, "HOME", 7),
            (2030, 7, 4, True, 1, 4, 0, 0, 5, 4, 0, "HOME", 7), (2030, 8, 4, True, 6, 2, 0, 0, 5, 4, 0, "HOME", 7)]
    seeds = {(2030, t): t for t in range(1, 9)}
    c = ls.classify(pd.DataFrame(rows, columns=MATCH_COLS), s, seeds).set_index("matchup_id").stage
    assert c[[1, 2, 4, 5, 7]].eq("playoff").all()
    assert c[[3, 6, 8]].eq("consolation").all()           # 7 v 8 unseeded; 3 v 5 and 6 v 2 already out


def test_team_games_have_both_managers_and_count_only_real_games():
    g = games()
    assert len(g) == 2 * 12
    ann = g[(g.season == 2026) & (g.team_id == 3) & (g.matchup_period == 1)].iloc[0]
    assert (ann.result, ann.cat_w, ann.cat_l, ann.opp_team_name) == ("W", 6, 3, "Cid City")
    assert ann.manager == 1 and ann.opp_manager == 3
    counted = g[g.counts]
    assert set(counted.stage) == {"regular", "playoff"}
    assert not counted.status.isin(["void", "live"]).any()
    assert len(counted) == 2 * (4 + 1 + 3)                 # 2025: 4 regular + the final; 2026: 3 finished, not void


# ---------------------------------------------------------------- categories
def test_week_totals_sum_makes_and_attempts():
    w = ls.week_totals(cats()).set_index(["matchup_id", "team_id"])
    assert w.loc[(3, 3), "FG%"] == pytest.approx(0.5)
    assert math.isnan(w.loc[(4, 1), "FG%"])                 # no attempts: no percentage


def test_all_play_record_per_week():
    w = ls.week_totals(cats())
    ap = ls.all_play(w[w.matchup_period == 1]).set_index("team_id")
    assert ap.ap_n.eq(3).all()
    assert (ap.ap_w + ap.ap_l + ap.ap_t).eq(3).all()
    assert ap.loc[4, ["ap_w", "ap_l", "ap_t"]].tolist() == [3, 0, 0]      # best at everything that week
    assert ap.loc[2, ["ap_w", "ap_l", "ap_t"]].tolist() == [0, 3, 0]
    assert sorted(ls.all_play(w[w.matchup_period == 2]).team_id) == [2, 3]   # the empty week sits out
    assert ls.all_play(w.iloc[0:0]).empty


def test_all_play_fewer_turnovers_wins():
    w = ls.week_totals(pd.DataFrame([cat_row(2026, 1, 1, 1, 100, to=10), cat_row(2026, 1, 1, 2, 100, to=20)]))
    ap = ls.all_play(w).set_index("team_id")
    assert ap.loc[1, ["ap_w", "ap_l", "ap_t"]].tolist() == [1, 0, 0]       # identical but for TO: fewer wins
    assert ap.loc[2, ["ap_w", "ap_l", "ap_t"]].tolist() == [0, 1, 0]


def test_luck_hand_worked_and_regular_season_only():
    g, ap = games(), ls.all_play(ls.week_totals(cats()))
    lk = ls.luck(g, ap)
    by = (lk.actual - lk.expected).groupby(lk.team_id).sum()
    # Cid (team 1), week 1: lost to Ann, but his totals beat Bo's and lost to Ann's and Fay's: 0 - 1/3.
    # Week 2 was void, so that's all.
    assert by[1] == pytest.approx(-1 / 3)
    # Ann (team 3), week 1: won, 2 of 3 all-play (beat Cid and Bo, lost to Fay): 1 - 2/3.
    # Week 2: only Bo also had stats; she lost to him in the game and in all-play: 0 - 0.
    assert by[3] == pytest.approx(1 / 3)
    po = g.copy()
    po.loc[(po.season == 2026) & (po.matchup_period == 1), "stage"] = "playoff"
    assert ls.luck(po, ap).query("matchup_period == 1").empty            # playoff weeks don't count


def test_strength_sums_makes_and_attempts_over_weeks():
    w = ls.week_totals(pd.DataFrame([
        cat_row(2026, 1, 1, 1, 100, fgm=40, fga=90, ftm=15, fta=20), cat_row(2026, 2, 2, 1, 100, fgm=10, fga=10, ftm=1, fta=10),
        cat_row(2026, 1, 1, 2, 100, fgm=49, fga=100, ftm=10, fta=20), cat_row(2026, 2, 2, 2, 100, fgm=49, fga=100, ftm=10, fta=20)]))
    s = ls.strength(w).set_index("team_id")
    assert s.loc[1, "FG%"] == pytest.approx(50 / 100)          # not the mean of .444 and 1.000
    assert s.loc[1, "FT%"] == pytest.approx(16 / 30)           # not the mean of .750 and .100
    assert s.loc[1, "rank_FG%"] == 1 and s.loc[1, "rank_FT%"] == 1 and s.loc[1, "weeks"] == 2


def test_strength_ranks_turnovers_low_first():
    s = ls.strength(ls.week_totals(cats())[lambda d: d.matchup_period == 1]).set_index("team_id")
    assert s.loc[4, "rank_PTS"] == 1 and s.loc[2, "rank_PTS"] == 4
    assert s.loc[4, "rank_TO"] == 1 and s.loc[2, "rank_TO"] == 4          # 8 turnovers beat 30
    assert s.loc[2, "FG%"] == pytest.approx(30 / 90)
    assert ls.strength(pd.DataFrame(columns=cats().columns)).empty


# ---------------------------------------------------------------- streaks and head-to-head
def test_runs_and_current_streak():
    assert ls.runs(["W", "W", "L", "T", "L", "L", "L", "W"]) == [
        ("W", 2, 0, 1), ("L", 1, 2, 2), ("L", 3, 4, 6), ("W", 1, 7, 7)]
    assert ls.runs([]) == []
    assert ls.current_streak(["W", "L", "L"]) == "L2"
    assert ls.current_streak(["W", "T"]) == "T1"
    assert ls.current_streak([]) is None


def test_head_to_head_by_manager_across_team_ids():
    h = {(x["a"], x["b"]): x for x in ls.head_to_head(games())}
    ann_cid = h[(1, 3)]                                    # 2025 as teams 1 v 3, 2026 as 3 v 1
    assert (ann_cid["w"], ann_cid["l"], ann_cid["t"]) == (2, 0, 0)
    assert (ann_cid["cat_games"], ann_cid["cat_w"], ann_cid["cat_l"]) == (1, 6, 3)
    assert ann_cid["last"] == {"season": 2026, "week": 1, "result": "W", "stage": "regular", "score": "6-3"}
    ann_dee = h[(1, 4)]
    assert ann_dee["playoff"] == {"w": 0, "l": 1, "t": 0} and ann_dee["last"]["score"] == "99-101"
    assert (2, 3) not in h                                 # their only game was consolation
    back = ls.flip(ann_cid)
    assert (back["a"], back["w"], back["l"], back["cat_w"], back["last"]["result"], back["last"]["score"]) == (3, 0, 2, 3, "L", "3-6")


def test_streak_records_count_every_game_played_across_seasons():
    s = ls.streak_records(games(), current_managers={1, 2, 3, 5})
    ann = [x for x in s["win"] if x["manager"] == 1][0]
    assert ann["length"] == 2 and ann["to"] == {"season": 2025, "week": 2}      # the 2025 final loss ends it
    cid = [x for x in s["loss"] if x["manager"] == 3][0]
    assert cid["length"] == 4 and cid["active"]           # the consolation loss counts; the void week is skipped
    assert cid["from"] == {"season": 2025, "week": 1} and cid["to"] == {"season": 2026, "week": 1}


def test_streak_active_only_for_managers_still_in_the_league():
    every = ls.streak_records(games(), current_managers={1, 2, 3, 5}, top=50)["win"]
    dee = [x for x in every if x["manager"] == 4 and x["to"] == {"season": 2025, "week": 3}][0]
    assert not dee["active"]                              # won his last game, but left after 2025
    every = ls.streak_records(games(), current_managers=None, top=50)["win"]
    assert [x for x in every if x["manager"] == 4 and x["to"]["week"] == 3][0]["active"]


def test_week_highs_use_7_day_weeks_only():
    m = matchups()
    m.loc[(m.season == 2026) & (m.matchup_period == 1), "days"] = 14    # week 1 had Fay's 600 points
    hi = ls.week_highs(games(m), ls.week_totals(cats()))
    assert hi["PTS"][0]["value"] == 501 and {x["week"] for x in hi["PTS"]} == {2}


def test_closest_counts_fewer_turnovers_as_the_win():
    g = pd.DataFrame([{"counts": True, "result": "W", "cat_w": 5, "cat_l": 4, "cat_t": 0, "season": 2026, "matchup_id": 1,
                       "matchup_period": 3, "stage": "regular", "team_id": 1, "opp_id": 2, "manager": 1, "opp_manager": 2,
                       "team_name": "A", "opp_team_name": "B", "pts": 0, "opp_pts": 0}])
    a = {"PTS": 500, "REB": 40, "AST": 30, "3PM": 10, "STL": 8, "BLK": 5, "TO": 50, "FG%": 0.48, "FT%": 0.80}
    b = {"PTS": 400, "REB": 50, "AST": 20, "3PM": 12, "STL": 9, "BLK": 6, "TO": 51, "FG%": 0.47, "FT%": 0.70}
    w = pd.DataFrame([{"season": 2026, "matchup_id": 1, "team_id": 1, **a}, {"season": 2026, "matchup_id": 1, "team_id": 2, **b}])
    c = ls.closest(g, w)
    assert len(c) == 1 and c[0]["cat"] == "TO" and c[0]["winner_value"] == 50    # 1 of 51 beats FG% .01 of .48


def test_bench_losses_include_consolation_games():
    b = pd.DataFrame([{"season": 2025, "matchup_id": 6, "matchup_period": 3, "team_id": 3, "opponent_id": 2, "result": "L",
                       "games_left_on_bench": 3, "wins_with_bench": 5, "losses_with_bench": 4}])
    out = {r["manager"]: r for r in ls.bench_summary(b, games(), 2026)["managers"]}
    assert out[3]["weeks_lost"] == 1 and out[3]["games_left"] == 3            # Cid's consolation loss


# ---------------------------------------------------------------- payload
def assert_plain(x, path="payload"):
    """Only JSON types (plus the as_of timestamp, which the API's clean() turns into a string); no NaN."""
    if isinstance(x, dict):
        for k, v in x.items():
            assert isinstance(k, str), path
            assert_plain(v, f"{path}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            assert_plain(v, f"{path}[{i}]")
    elif isinstance(x, float):
        assert not math.isnan(x), path
    else:
        assert x is None or isinstance(x, (str, bool, int, pd.Timestamp)), f"{path}: {type(x)}"
        assert not isinstance(x, np.generic), path


def test_payload_shape():
    p = ls.payload(seasons(), teams(), matchups(), cats(), bench(), 2026)
    assert_plain(p)
    json.dumps(p, default=str)
    assert p["week"] == 3 and p["regular_weeks"] == 3 and p["is_categories"]
    assert [s["format"] for s in p["seasons"]] == ["points", "categories"]
    assert [s["void_games"] for s in p["seasons"]] == [0, 1]
    assert [s["finished"] for s in p["seasons"]] == [True, False]

    mg = {m["id"]: m for m in p["managers"]}
    assert mg[1]["team_id"] == 3 and mg[1]["team_name"] == "Ann Again" and mg[1]["seasons"] == [2025, 2026]
    assert not mg[4]["active"] and mg[4]["team_id"] is None        # left after 2025
    assert mg[2]["co_owners"] == ["Eve"]

    at = {r["manager"]: r for r in p["all_time"]}
    assert (at[1]["w"], at[1]["l"], at[1]["t"]) == (3, 1, 0) and at[1]["playoff"] == {"w": 0, "l": 1, "t": 0}
    assert at[4]["titles"] == 1 and at[4]["title_seasons"] == [2025] and at[4]["finals"] == 1
    assert at[1]["finals"] == 1 and at[1]["best_finish"] == 2 and at[1]["playoffs"] == 1
    assert at[3]["cat_w"] == 3 and at[3]["cat_l"] == 6
    assert at[4]["cat_pct"] is None and at[4]["moves_season"] is None    # never played a category season
    assert at[5]["sweeps"] == 1 and at[2]["swept"] == 1
    assert at[1]["moves"] == 16 and at[1]["moves_season"] == 6

    st = p["standings"]
    assert [r["team_id"] for r in st] == [3, 2, 4, 1]                   # by seed
    ann = st[0]
    assert (ann["cat_w"], ann["cat_l"], ann["streak"]) == (10, 8, "L1")
    assert ann["ranks"]["PTS"] in (1, 2) and set(ann["cats"]) == set(ls.CATS)
    assert st[3]["ranks"] is not None                                   # Cid played week 1
    assert st[3]["luck"] == -0.33 and ann["luck"] == 0.33               # see test_luck_hand_worked...

    wk = p["this_week"]
    assert len(wk["matchups"]) == 2 and not wk["playoffs"]
    card = wk["matchups"][0]
    assert card["home"]["team_id"] == 3 and card["score"] == {"home": 2, "away": 1, "ties": 0}
    assert card["home"]["cats"]["PTS"] == 100 and wk["matchups"][1]["home"]["cats"] is None   # no stats yet
    assert card["h2h"] is None                                           # Ann and Fay have never met
    assert wk["matchups"][1]["h2h"] is None                              # Cid v Bo: only a consolation game
    finishes = [f for f in p["finishes"] if f["manager"] == 1]
    assert finishes == [{"manager": 1, "season": 2025, "rank": 2, "seed": 1, "provisional": False},
                        {"manager": 1, "season": 2026, "rank": 1, "seed": 1, "provisional": True}]
    rec = p["records"]
    assert rec["blowouts"][0]["score"] == "9-0" and rec["blowouts"][0]["winner"] == 5
    assert rec["closest"][0]["cat"] == "PTS" and rec["closest"][0]["winner_value"] == 501
    assert rec["week_highs"]["PTS"][0]["value"] == 600 and rec["week_highs"]["TO"][0]["value"] == 30
    assert rec["season_cats"] == []                                     # no finished category season
    b = {r["manager"]: r for r in p["bench"]["managers"]}
    assert b[1]["weeks_lost"] == 1 and b[3]["weeks_lost"] == 0 and len(p["bench"]["weeks"]) == 1


def test_payload_with_no_category_data_yet():
    """Opening day: nothing finished, no category rows, no bench rows."""
    m = matchups()
    m.loc[m.season == 2026, "winner"] = "UNDECIDED"
    s = seasons()
    s.loc[s.season == 2026, "current_matchup_period"] = 1
    p = ls.payload(s, teams(), m, cats().iloc[0:0], bench().iloc[0:0], 2026)
    assert_plain(p)
    assert all(r["cats"] is None and r["luck"] is None and r["streak"] is None for r in p["standings"])
    assert p["bench"] == {"managers": [], "weeks": []}
    assert all(c["home"]["cats"] is None for c in p["this_week"]["matchups"])
    assert p["records"]["closest"] == [] and p["records"]["week_highs"]["PTS"] == []


def test_payload_with_an_ownerless_team():
    """A team with no owner (an abandoned team ESPN still schedules) gets its own placeholder manager,
    labelled by its team name, instead of being dropped or merged into someone else."""
    t = teams()
    t.loc[(t.season == 2026) & (t.team_id == 4), ["member_id", "display_name"]] = None
    p = ls.payload(seasons(), t, matchups(), cats(), bench(), 2026)
    assert_plain(p)
    ghost = [m for m in p["managers"] if m["name"] == "Fay Play"]
    assert len(ghost) == 1 and ghost[0]["team_id"] == 4 and ghost[0]["active"]
    assert {r["manager"] for r in p["all_time"]} == {m["id"] for m in p["managers"]}


def test_unplayed_playoffs_count_the_title_only():
    """A season whose playoff games were all void (2020's shutdown): ESPN's ranks follow the seeds, so the title is
    kept (flagged on the page) but the season adds nothing to playoffs, finals or best finish."""
    m = matchups()
    m.loc[(m.season == 2025) & m.is_playoff, ["home_points", "away_points"]] = 0
    p = ls.payload(seasons(), teams(), m, cats(), bench(), 2026)
    assert [s["playoffs_played"] for s in p["seasons"]] == [False, True]
    at = {r["manager"]: r for r in p["all_time"]}
    assert at[4]["titles"] == 1 and at[4]["title_seasons"] == [2025]
    assert (at[4]["finals"], at[4]["playoffs"], at[4]["best_finish"]) == (0, 0, None)
    assert (at[1]["finals"], at[1]["playoffs"], at[1]["best_finish"]) == (0, 0, None)
