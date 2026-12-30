"""analysis/roster_report.py: the lineup planner, swaps, plan, streaming and tags (offline, small made-up leagues)."""
import re
import sys
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import dynasty as dy  # noqa: E402
import lineup  # noqa: E402
import roster_report as rr  # noqa: E402

BASE = dict(PTS=14, REB=5, AST=3, STL=1, BLK=.5, FG3M=1.5, TOV=1.5, FGM=5, FGA=11, FTM=2, FTA=2.5)


def line(**kw):
    return np.array([float({**BASE, **kw}[c]) for c in rr.LINE])


def outlook(n=9, days=7, seed=0, extra=None, p=1.0):
    """My players 1..n and the opponent's 101..107, everyone eligible everywhere, games every other day."""
    rng = np.random.default_rng(seed)
    games, val = {}, {}
    for i in list(range(1, n + 1)) + list(range(101, 108)):
        val[i] = float(rng.normal(-1, 1))
        for d in range(days):
            if rng.random() < 0.5:
                games[i, d] = (p, line(PTS=14 + val[i]))
    for i, (v, x, on) in (extra or {}).items():
        val[i] = v
        games.update({(i, d): (1.0, x) for d in on})
    elig = {i: set(lineup.SLOTS[:5]) for i in val}
    return rr.Outlook(games, val, elig, [rr.Week(1, list(range(days)), list(range(101, 108)), 9)])


def test_starters_match_the_lineup_optimizer():
    rng = np.random.default_rng(3)
    for _ in range(30):
        ids = list(range(10))
        o = rr.Outlook({(i, 0): (float(rng.uniform(.3, 1)), line()) for i in ids}, {i: float(rng.normal(-2, 3)) for i in ids},
                       {i: set(rng.choice(lineup.SLOTS[:5], 2, replace=False)) for i in ids}, [])
        v = np.array([o.games[i, 0][0] * (o.val[i] - rr.EMPTY) for i in ids])
        k = lineup.best_starters([{"elig": o.elig[i]} for i in ids], v, np.ones(10, bool))
        assert set(o.starters(ids, 0)) == {ids[j] for j in k}


def test_a_small_gap_in_availability_does_not_outweigh_value():
    ids = list(range(8))                                    # 8 players for 7 slots
    o = rr.Outlook({(i, 0): (0.90 if i == 0 else 0.95, line()) for i in ids}, {i: -3.0 for i in ids} | {0: 1.0},
                   {i: set(lineup.SLOTS[:5]) for i in ids}, [])
    assert 0 in o.starters(ids, 0)


def test_category_odds_agree_with_the_simulation():
    o = outlook(p=0.9)
    mine, opp = list(range(1, 10)), o.weeks[0].opp_ids
    rng, S = np.random.default_rng(1), 6000

    def sim(ids):
        tot = np.zeros((S, len(rr.LINE)))
        for d in range(7):
            on = o.starters(ids, d)
            if on:
                x = lineup.draw(rng, np.broadcast_to(np.stack([o.games[i, d][1] for i in on]), (S, len(on), len(rr.LINE))))
                tot += (x * (rng.random((S, len(on))) < 0.9)[..., None]).sum(1)
        return tot
    r = lineup.results(sim(mine), sim(opp))[0]
    assert np.abs(o.category_odds(mine)[0] - ((r > 0) + 0.5 * (r == 0)).mean(0)).max() < 0.05


def test_turnovers_count_against_you():
    o = outlook(extra={50: (3.0, line(TOV=0), range(7)), 51: (3.0, line(TOV=6), range(7))})
    t = rr.CATS.index("TOV")
    rest = list(range(1, 9))
    assert o.category_odds(rest + [50])[0, t] > o.category_odds(rest + [51])[0, t]


def test_scores_with_equals_scoring_each_roster():
    o = outlook(extra={50 + k: (float(k), line(BLK=k), range(k, 7, 2)) for k in range(4)})
    ids, adds = list(range(1, 10)), [50, 51, 52, 53]
    assert np.allclose(o.scores_with(ids, 9, adds), [o.score(ids[:-1] + [a]) for a in adds])
    assert np.allclose(o.scores_with(ids, 9, adds, 3), [o.score(rr.moved(ids, [(9, a, 0, 3)])) for a in adds])
    late = [dict(rr.swaps(o, ids, [9], adds, d)[9]) for d in (0, 6)]
    assert late[0] != late[1]                               # what he did before the swap still counts


def test_a_nearly_finished_matchup_weighs_what_is_left_of_it():
    o = outlook()
    o.weeks = [rr.Week(1, [6], o.weeks[0].opp_ids, share=1 / 7), rr.Week(2, list(range(6)), o.weeks[0].opp_ids, share=1.0)]
    per = o.category_odds(list(range(1, 10))).sum(-1)
    assert o.score(list(range(1, 10))) == pytest.approx((per[0] / 7 + per[1]) / (8 / 7))


def test_plan_never_repeats_a_player_and_counts_earlier_moves():
    star = {50 + k: (4.0 - k, line(REB=12, BLK=2, AST=8, STL=2), range(7)) for k in range(4)}
    o, ids = outlook(extra=star), list(range(1, 10))
    moves = rr.plan(o, ids, ids, list(star), o.days, min_gain=0.0)
    assert 1 < len(moves) <= rr.MAX_MOVES
    assert len({m[1] for m in moves}) == len({m[0] for m in moves}) == len(moves)
    assert [m[3] for m in moves] == list(range(len(moves)))                         # one add a day
    for k, m in enumerate(moves):                           # each gain is on top of the moves before it
        assert m[2] == pytest.approx(o.score(rr.moved(ids, moves[:k + 1])) - o.score(rr.moved(ids, moves[:k])))
    assert rr.moved(ids, moves)(0) == [i for i in ids if i != moves[0][0]] + [moves[0][1]]
    assert len(rr.plan(o, ids, ids, list(star), [6], min_gain=0.0)) <= 1             # one day left, one add
    assert rr.plan(o, ids, [], list(star), o.days) == [] and rr.plan(o, ids, ids, [], o.days) == []
    assert rr.plan(o, ids, ids, list(star), o.days, min_gain=99) == [] and rr.plan(o, ids, ids, list(star), []) == []


def test_the_whole_advice_never_adds_two_players_on_one_day(monkeypatch):
    monkeypatch.setattr(rr, "STREAM_GAIN", -9)                                      # stream whatever it gains
    star = {50 + k: (4.0 - k / 4, line(REB=12, BLK=2, AST=8, STL=2), range(k % 2, 7, 2)) for k in range(10)}
    o, ids = outlook(extra=star), list(range(1, 10))
    moves, stream = rr.advise(o, ids, ids, list(star), o.days)
    assert moves and stream and stream["drop"] not in {m[0] for m in moves}
    assert min(stream["picks"]) > moves[-1][3]                                      # streaming waits for the swaps
    assert not set(stream["picks"].values()) & {m[1] for m in moves}
    roster = rr.streamed(rr.moved(ids, moves), stream["drop"], stream["picks"])
    held = [set(ids)] + [set(roster(d)) for d in o.days]
    assert all(len(b - a) <= 1 and len(b) == 9 for a, b in zip(held, held[1:]))


def test_an_open_roster_spot_is_filled_before_anyone_is_dropped():
    o, ids = outlook(n=6, extra={50: (3.0, line(REB=12), range(7))}), list(range(1, 7)) + [-1]
    assert rr.plan(o, ids, ids, [50], o.days)[0][:2] == (-1, 50)


@pytest.mark.parametrize("seed", range(8))
def test_free_room_is_used_before_anybody_is_dropped(seed):
    # weak players of every kind: the lineups start whoever plays, so to the model a drop can look better than an empty spot
    rng, ids, fas = np.random.default_rng(seed), list(range(1, 10)), [50, 51]
    o = outlook(seed=seed, extra={50: (3.0, line(REB=9, BLK=1.5), range(7)), 51: (1.0, line(AST=7), range(0, 7, 2))})
    for i, d in [k for k in o.games if k[0] in ids]:
        o.games[i, d] = (1.0, line(PTS=rng.normal(14, 4), FGA=rng.normal(12, 3), TOV=rng.uniform(0, 4)))
    plan = lambda ids, **k: [m[0] for m in rr.plan(o, ids, ids, fas, o.days, min_gain=-9, **k)]   # noqa: E731
    assert plan(ids + [-1])[0] == -1 and rr.best_stream(o, ids + [-1], ids + [-1], fas, o.days)["drop"] == -1
    out = ids[seed]                                         # he can go to IR: before a drop, after an open spot
    assert plan(ids, to_ir={out})[0] == out and rr.best_stream(o, ids, ids, fas, o.days, to_ir={out})["drop"] == out
    assert plan(ids + [-1], to_ir={out}) == [-1, out]


def test_candidates_are_likely_to_play_and_best_first():
    o = outlook(extra={50: (1.0, line(), range(7)), 51: (1.0, line(), range(2)), 52: (9.0, line(), range(7))})
    o.games.update({(52, d): (0.2, line()) for d in range(7)})
    assert rr.candidates(o, [50, 51, 52, 99]) == [50, 51]


def test_stream_takes_the_nth_best_and_keeps_him_on_empty_days():
    fas = {50: (3.0, line(), [0, 1]), 51: (2.0, line(), [0, 1]), 52: (1.0, line(), [0])}
    o = rr.Outlook({}, {}, {}, [rr.Week(1, [0, 1, 2], [])])
    for i, (v, x, on) in fas.items():
        o.val[i], o.elig[i] = v, {"PG"}
        o.games.update({(i, d): (1.0, x) for d in on})
    assert rr.stream_picks(o, [], None, list(fas), [0, 1, 2], pick=1) == {0: 50, 1: 50, 2: 50}
    assert rr.stream_picks(o, [], None, list(fas), [0, 1, 2], pick=3) == {0: 52, 1: 51, 2: 51}      # only 2 on day 1: the last of them


def test_tags():
    t = lambda **k: rr.tag(**{**dict(slot="BE", franchise=False, in_plan=False, stream=False, best_gain=0.0, trend=0.0), **k})[0]
    assert t(slot="IR", in_plan=True) == "Injured"
    assert t(franchise=True, best_gain=1.0) == "Keep"
    assert t(franchise=True, trend=-rr.SLUMP) == "Watch"
    assert t(in_plan=True, stream=True) == "Swap"
    assert t(stream=True) == "Stream"
    assert t(held=True, best_gain=1.0) == "Hold" and t(held=True, franchise=True) == "Keep"
    assert t(best_gain=rr.WATCH_GAIN) == "Watch"
    assert t(trend=-rr.SLUMP) == "Watch"
    assert t(trend=None) == t() == t(best_gain=None) == "Keep"


def test_projected_games_ir_injury_and_games_already_in_the_totals():
    today = date(2026, 12, 23)
    row = {c: 5.0 for c in ("pts", "reb", "ast", "stl", "blk", "tov", "fg3m", "fgm", "fga", "ftm", "fta")}
    rows = pd.DataFrame([dict(row, espn_player_id=i, game_date=today + timedelta(k), team=t, p_play=0.9, minutes=30)
                         for i, t in ((1, "DET"), (2, "BOS"), (3, "DAL")) for k in (-1, 0, 2)])
    games, lines = rr.projected_games(rows, {3: "OUT"}, today, ir={2}, done={(today, "DET")})
    assert (1, today) not in games and (1, today - timedelta(1)) not in games       # box score in, yesterday
    assert games[1, today + timedelta(2)][0] > 0.8
    assert games[2, today][0] == games[2, today + timedelta(2)][0] == 0              # IR slot
    assert games[3, today][0] == 0 < games[3, today + timedelta(2)][0] < 0.5         # OUT today, maybe back later
    assert set(lines) == {1, 2, 3}


def test_matchups_stop_where_the_projections_do():
    d = date(2026, 12, 21)
    wk = pd.DataFrame([dict(team_id=t, opp_team_id=5 - t, matchup_period=10 + k, first_day=d + timedelta(7 * k),
                            last_day=d + timedelta(7 * k + 6), stats={"PTS": 90.0, "TO": 7.0} if (k, t) == (0, 4) else {})
                       for k in range(5) for t in (1, 4)])
    out = rr.matchups(wk, 4, d + timedelta(20), {1: [7]}, d)
    assert [w.period for w in out] == [10, 11, 12] and out[0].opp_ids == [7]
    assert out[0].me[lineup.I["PTS"]] == 90 and out[0].me[lineup.I["TOV"]] == 7 and out[1].me.sum() == 0
    assert [w.period for w in rr.matchups(wk, 4, d + timedelta(15), {}, d)] == [10, 11]
    assert rr.matchups(wk, 4, d + timedelta(3), {}, d)[0].days[-1] == d + timedelta(3)   # the first one, cut short
    sunday = rr.matchups(wk, 4, d + timedelta(20), {}, d + timedelta(6))
    assert sunday[0].days == [d + timedelta(6)] and [w.share for w in sunday] == [pytest.approx(1 / 7), 1, 1]


class FakeModel:
    """trade_eval.Model as windows() and report() use it: z = the line itself, summed."""
    season = 2027

    def __init__(self):
        self.A = pd.DataFrame([dict(PLAYER_ID=1, season=s, GP=g, **{**BASE, "PTS": p}) for s, g, p in ((2025, 10, 10), (2026, 30, 20))])

    def line(self, pid, s):
        r = self.A[(self.A.PLAYER_ID == pid) & (self.A.season == s)]
        return None if r.empty else r.iloc[0]

    def z(self, x):
        zz = {"z_" + c: x[c] for c in ("PTS", "REB", "AST", "STL", "BLK", "FG3M", "TOV")} | {"z_FG": 0.0, "z_FT": 0.0}
        return zz | {"z9": sum(zz.values())}


def test_windows_career_is_weighted_by_games_and_missing_ones_are_none():
    w = rr.windows(FakeModel(), {"nba_player_id": 1, "gp": 0}, None)
    assert w["career"]["z"][0] == pytest.approx(17.5) and w["career"]["gp"] == 40 and w["career"]["since"] == 2025
    assert w["last_season"]["z"][0] == 20
    assert w["last10"] is w["season"] is w["proj"] is None
    assert rr.windows(FakeModel(), {"nba_player_id": None}, line())["proj"]["z"][0] == 14


def report_case(extra):
    """(S, weeks) for report(): team 4 is players 1-9, with 9 on IR; players 1-8 and the opponent's 101-107 play; `extra` are free."""
    d0 = date(2026, 12, 23)
    o = outlook(extra=extra)
    ids = [i for i in o.val]
    recs = {i: dict(espn_player_id=i, nba_player_id=i, player_name=f"P{i}", nba_team="DET", positions="PG,C", roster_status="FREEAGENT",
                    fantasy_team_id=4 if i < 10 else 9 if i > 100 else None, lineup_slot="IR" if i == 9 else "BE" if i < 10 else None,
                    injury_status="ACTIVE", gp=20, l10_gp=10, l10_from=d0, last_game=d0, minutes=30.0, l10_minutes=28.0,
                    **{k: v for c, k in rr.FORM_COLS.items() for v in [float(BASE[c])]},
                    **{"l10_" + k: float(BASE[c]) for c, k in rr.FORM_COLS.items()}) for i in ids}
    games = {(i, d0 + timedelta(d)): g for (i, d), g in o.games.items() if i != 3}
    S = dict(recs=recs, games=games, lines={i: line() for i in ids}, val=o.val, free=list(extra), last=d0 + timedelta(6), elig=o.elig, today=d0, first_tip=None,
             dynasty=dy.Values(rank={1: 5}, future={1: 9.0}), similar={"2": {"like": [[50, .9], [101, .8]]}})
    return S, pd.DataFrame([dict(team_id=t, opp_team_id=13 - t, matchup_period=10, first_day=d0, last_day=d0 + timedelta(6), stats={}) for t in (4, 9)])


def test_report_puts_it_together():
    S, wk = report_case({50: (4.0, line(REB=14, BLK=3), range(7)), 51: (-6.0, line(PTS=2), range(7))})
    recs, d0 = S["recs"], S["today"]
    r = rr.report(S, FakeModel(), wk, 4, spots=8)
    by = {p["id"]: p for p in r["players"]}
    assert set(by) == set(range(1, 10)) and by[9]["tag"] == "Injured" and by[1]["why"] == "franchise" and by[1]["franchise"]
    assert r["moves"][0]["add"] == 50 and by[r["moves"][0]["drop"]]["tag"] == "Swap" and r["moves"][0]["drop"] not in (1, 9)
    assert r["odds"]["cats_after"] > r["odds"]["cats"]
    assert by[2]["similar_free"][0]["id"] == 50 and by[2]["similar_free"][0]["gain"] is not None
    assert [x["id"] for x in by[2]["similar_owned"]] == [101]
    seen = set(re.findall(r"'(?:id|add|drop)': (\d+)", str({k: r[k] for k in ("players", "moves", "stream")})))
    assert seen <= set(r["people"])                         # the page can name everyone it mentions
    assert r["moves"][0]["date"] == d0
    assert all(len(p["options"]) == 2 for p in r["players"] if p["id"] != 9)         # also for whoever has no game left
    # the same roster when everyone he could drop is worth a lot later: nobody goes, and the page says why
    held = rr.report(S | {"dynasty": dy.Values(rank={1: 5}, future={i: 60.0 for i in range(1, 10)}, young={2})}, FakeModel(), wk, 4, spots=8)
    assert held["moves"] == [] and held["stream"] is None
    why = {p["id"]: p for p in held["players"]}
    assert why[r["moves"][0]["drop"]]["tag"] == "Hold" and why[1]["tag"] == "Keep" and why[2]["prospect"]
    assert r["moves"][0]["future"] == 0
    # 8 active players, 9 active spots and P9 healthy on IR: the ninth spot is his, so an add still costs somebody
    assert rr.report(S, FakeModel(), wk, 4, spots=9)["moves"][0]["drop"] is not None
    recs[9]["injury_status"] = "OUT"                        # still hurt: the spot is open, and nobody is dropped for the first add
    assert rr.report(S, FakeModel(), wk, 4, spots=9)["moves"][0]["drop"] is None
    recs[9]["injury_status"] = "ACTIVE"
    # somebody is out and an IR slot is open: he goes there, nobody is dropped, and even a franchise player can
    first = r["moves"][0]["drop"]
    recs[1]["injury_status"] = recs[first]["injury_status"] = "OUT"
    full = rr.report(S | {"ir_slots": 1}, FakeModel(), wk, 4, spots=8)              # P9 is on the only IR slot
    assert not any(m["ir"] for m in full["moves"]) and "to_ir" not in {p["why"] for p in full["players"]}
    free_ir = rr.report(S | {"ir_slots": 2, "dynasty": dy.Values(rank={1: 5}, future={1: 9.0, first: 60.0})}, FakeModel(), wk, 4, spots=8)
    m = next(m for m in free_ir["moves"] if m["ir"])
    p = {p["id"]: p for p in free_ir["players"]}[m["drop"]]
    assert (p["tag"], p["why"]) == ("Injured", "to_ir") and m["future"] >= 0 and sum(x["ir"] for x in free_ir["moves"]) == 1
    both = rr.report(S | {"ir_slots": 3}, FakeModel(), wk, 4, spots=8)
    assert {p["id"] for p in both["players"] if p["why"] == "to_ir"} == {1, first}
    recs[1]["injury_status"] = recs[first]["injury_status"] = "ACTIVE"
    # once the first game has tipped, an add counts from tomorrow
    late = rr.report(S | {"first_tip": 19}, FakeModel(), wk, 4, spots=8, now=20)
    assert late["moves"][0]["date"] == d0 + timedelta(1)
    # a player on waivers can't be added for days, so he is never suggested
    recs[50]["roster_status"] = "WAIVERS"
    r = rr.report(S, FakeModel(), wk, 4, spots=8)
    assert 50 not in {m["add"] for m in r["moves"]} and all(x["id"] != 50 for p in r["players"] for x in p["options"])
    # no matchup (a bye, or eliminated): nothing was compared, and the page says so
    r = rr.report(S, FakeModel(), wk[wk.team_id == 9], 4, spots=8)
    assert r["odds"] is None and r["moves"] == [] and {p["why"] for p in r["players"]} == {"ir_over", "franchise", "no_matchup"}
    recs[9]["injury_status"] = "OUT"                        # P9 was healthy on his IR slot, which blocks adds
    assert {p["why"] for p in rr.report(S, FakeModel(), wk[wk.team_id == 9], 4, spots=8)["players"] if p["id"] == 9} == {"ir"}


def test_a_streamed_spot_can_be_that_of_a_player_who_goes_to_ir(monkeypatch):
    S, wk = report_case({60 + d: (5.0, line(REB=14, BLK=3), [d]) for d in range(7)})        # a different free agent every day
    S["recs"][2]["injury_status"] = S["recs"][9]["injury_status"] = "OUT"
    monkeypatch.setattr(rr, "plan", lambda *a, **k: [])                                      # no lasting swap
    s = rr.report(S | {"ir_slots": 2}, FakeModel(), wk, 4, spots=8)["stream"]
    assert s["drop"] == 2 and s["ir"] and s["future"] == 0
    s = rr.report(S | {"ir_slots": 2}, FakeModel(), wk, 4, spots=9)["stream"]                # an open spot goes first
    assert s["drop"] is None and not s["ir"]


def test_sql_params_can_be_replaced():
    from fbb.db import read_sql_file
    q = ROOT / "sql" / "analysis"
    assert "SELECT 2026 AS season" in read_sql_file(q / "roster_report_players.sql", season=2026)
    s = read_sql_file(q / "roster_report_weeks.sql", season=2026, today="2026-01-05")
    assert "2026-01-05" in s and "today::date" in s         # read_query passes dates as text


def test_a_drop_pays_for_the_future_value_it_gives_up():
    f = {1: 4.0, 2: 1.0, 50: 3.0}
    assert rr.price(f, 1, 50) == pytest.approx(rr.rate()) and rr.price(f, 1) == pytest.approx(4 * rr.rate())
    assert rr.price(f, 2, 50) == 0 and rr.price(f, -1, 50) == 0 and rr.price(None, 1) == 0      # gaining value is no discount
    o, ids = outlook(extra={50: (3.0, line(REB=12, BLK=2), range(7)), 51: (2.9, line(REB=12, BLK=2), range(7))}), list(range(1, 10))
    drop, add, gain, _ = rr.plan(o, ids, ids, [50, 51], o.days, max_moves=1)[0]
    # an asset isn't dropped for that gain: somebody else goes, or nobody
    assert rr.plan(o, ids, ids, [50, 51], o.days, max_moves=1, future={drop: 20.0})[0][0] != drop
    assert rr.plan(o, ids, [drop], [50, 51], o.days, future={drop: 20.0}) == []
    # unless the free agent is worth as much later on
    assert rr.plan(o, ids, [drop], [50, 51], o.days, max_moves=1, future={drop: 20.0, 51: 20.0})[0][1] == 51
    # late in the season the same drop costs more
    little = {drop: (gain - rr.SWAP_GAIN) / rr.rate() - 0.01}
    assert rr.plan(o, ids, [drop], [50, 51], o.days, max_moves=1, future=little) and rr.plan(o, ids, [drop], [50, 51], o.days, future=little, per_point=rr.rate(3)) == []


def test_streaming_pays_for_the_whole_player():
    fas = {50 + k: (4.0 - k / 4, line(REB=12, BLK=2, AST=8, STL=2), range(k % 2, 7, 2)) for k in range(10)}
    o, ids = outlook(extra=fas), list(range(1, 10))
    s = rr.best_stream(o, ids, ids, list(fas), o.days)
    assert s["net"] == s["gain"]
    # what he's worth later comes off, whatever the free agents are worth: streaming keeps nobody
    alone = rr.best_stream(o, ids, [s["drop"]], list(fas), o.days, future={s["drop"]: 1.0, 50: 20.0})
    assert alone["net"] == pytest.approx(s["gain"] - rr.rate())
    # a trade piece is never streamed: somebody else's spot, or nobody's
    piece = {s["drop"]: rr.TRADE_PIECE}
    assert rr.best_stream(o, ids, ids, list(fas), o.days, future=piece)["drop"] != s["drop"]
    assert rr.best_stream(o, ids, [s["drop"]], list(fas), o.days, future=piece) is None
    assert rr.advise(o, ids, [s["drop"]], [], o.days, future=piece) == ([], None)
