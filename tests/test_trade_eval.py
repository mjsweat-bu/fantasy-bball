"""analysis/trade_eval.py: swapping the cached current season for fresh lines; the weekly draws. No database."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import trade_eval as te  # noqa: E402

COLS = ["PLAYER_ID", "PLAYER_NAME", "season", "AGE", "GP", "MIN"] + te.LINE


def line(pid, name, season, age, gp, pts):
    return {"PLAYER_ID": pid, "PLAYER_NAME": name, "season": season, "AGE": age, "GP": gp, "MIN": 30.0,
            **{c: 1.0 for c in te.LINE}, "PTS": pts}


def test_merge_current_season_replaces_lines_and_keeps_ages():
    cached = pd.DataFrame([
        line(1, "Vet", 2026, 29.0, 70, 20.0),
        line(1, "Vet", 2027, 30.0, 10, 18.0),          # stale: 10 games when cached
        line(2, "Sophomore", 2026, 20.0, 60, 9.0),     # no 2027 row in the cache yet
        line(3, "Gone", 2027, 33.0, 4, 2.0),           # in the cache, not in the fresh lines
    ], columns=COLS)
    fresh = pd.DataFrame([
        {k: v for k, v in line(1, "Vet", 0, 0, 21, 25.0).items() if k not in ("season", "AGE")},
        {k: v for k, v in line(2, "Sophomore", 0, 0, 15, 12.0).items() if k not in ("season", "AGE")},
        {k: v for k, v in line(9, "Rookie", 0, 0, 2, 3.0).items() if k not in ("season", "AGE")},
    ])
    out = te.merge_current_season(cached, fresh, 2027)

    assert list(out.columns) == COLS
    assert len(out[out.season == 2026]) == 2                       # past seasons untouched
    cur = out[out.season == 2027].set_index("PLAYER_ID")
    assert sorted(cur.index) == [1, 2]                             # stale-only and age-less players dropped
    assert cur.loc[1, "GP"] == 21 and cur.loc[1, "PTS"] == 25.0    # fresh line wins
    assert cur.loc[1, "AGE"] == 30.0                               # age from the cached current-season row
    assert cur.loc[2, "AGE"] == 21.0                               # else last season's age + 1


def test_league_sim_draws_makes_out_of_the_drawn_attempts():
    """A team-week's FG% / FT% vary like binomial shooting on its attempts (independent Poissons for makes and
    attempts gave sd 0.029 / 0.077 here instead of 0.017 / 0.026), and makes never exceed attempts."""
    L = object.__new__(te.League)                       # only what sim_team reads
    L.days, L.weeks, L.week_of_day, L.seed = list(range(7)), [1], np.zeros(7, int), 7
    L.games = {"T": set(range(7))}
    line = np.array([20, 5, 4, 1, 1, 2, 2, 8, 17, 4, 5], float)          # per game: 8 of 17 FG, 4 of 5 FT
    ps = {f"P{i}": {"name": f"P{i}", "team": "T", "p_play": 1.0, "pos": {"PG", "SG", "SF", "PF", "C"},
                    "val": 1.0, "line": line} for i in range(7)}
    out, _ = L.sim_team(1, ps, 4000)
    i = {c: k for k, c in enumerate(te.LINE)}
    w = out[:, 0]
    fg, ft = w[:, i["FGM"]] / w[:, i["FGA"]], w[:, i["FTM"]] / w[:, i["FTA"]]
    assert abs(fg.mean() - 8 / 17) < 0.002 and abs(ft.mean() - 0.8) < 0.003
    assert abs(fg.std() - np.sqrt(8 / 17 * 9 / 17 / (49 * 17))) < 0.002     # 49 starts
    assert abs(ft.std() - np.sqrt(0.8 * 0.2 / (49 * 5))) < 0.003
    assert (w[:, i["FGM"]] <= w[:, i["FGA"]]).all() and (w[:, i["FTM"]] <= w[:, i["FTA"]]).all()
    again, _ = L.sim_team(1, ps, 4000)
    assert (again == out).all()                          # seeded by (team, sim): an unchanged roster reproduces


# ---------------------------------------------------------------- roster spots after a trade (trade_rosters)
class RosterLeague:
    """Enough of trade_eval.League for trade_rosters: team 4 (mine) and team 7 each hold 17 players the simulation
    can use plus one it can't ('Hurt' / 'Hurt7'), so both rosters are full at 18. Value = the number in the name."""
    my_team = 4

    def __init__(self):
        mine, theirs = [f"M{i:02d}" for i in range(17)] + ["Hurt"], [f"T{i:02d}" for i in range(17)] + ["Hurt7"]
        self.rosters = pd.DataFrame({"team_id": [4] * 18 + [7] * 18, "player_name": mine + theirs})

    def player(self, r, form_only, my_targets):
        if r.player_name.startswith("Hurt"):
            return None
        v = float(r.player_name[1:])
        return {"name": r.player_name, "val": v, "val_targets": v}

    def base(self):
        return {t: {p["name"]: p for p in (self.player(r, False, t == 4) for _, r in g.iterrows()) if p}
                for t, g in self.rosters.groupby("team_id")}


FAS = [{"name": f"FA{i}", "val": -1.0 - i, "val_targets": 50.0 - i} for i in range(4)]     # best first


def trade(give, get, drops=(), fas=FAS, **kw):
    L = RosterLeague()
    return te.trade_rosters(L, L.base(), 7, give, get, list(drops), "talent", 18, fas, **kw)


def test_trade_rosters_counts_real_roster_spots():
    # 1-for-3 on a full roster: two drops, the lowest value first (counting only simulated players made one)
    mine, part, dropped, added = trade(["M05"], ["T10", "T11", "T12"])
    assert dropped == {4: ["M00", "M01"], 7: []} and len(mine) == 17           # + Hurt = 18 spots
    assert added == {4: [], 7: ["FA0", "FA1"]} and len(part) == 17              # 18 - 3 + 1, refilled to 18
    # 2-for-2 where one incoming player can't be simulated: he still fills a spot, so no free agent comes in
    mine, part, dropped, added = trade(["M03", "M04"], ["Hurt7", "T05"])
    assert dropped == {4: [], 7: []} and added == {4: [], 7: []} and len(mine) == 16
    # the partner pushed over the limit (2-for-1 into a full roster) drops its lowest player it didn't receive
    mine, part, dropped, added = trade(["M03", "M04"], ["T05"])
    assert dropped == {4: [], 7: ["T00"]} and "M03" in part and "M04" in part
    assert added == {4: ["FA0"], 7: []} and mine["FA0"]["val"] == FAS[0]["val_targets"]   # valued for my targets


def test_trade_rosters_chosen_drops_count_and_pick_drop_chooses_the_rest():
    calls = []

    def pick(ros, part, keep):                          # the best player, to tell it apart from the default
        calls.append((len(part), set(keep)))
        return max((p for p in ros.values() if p["name"] not in keep), key=lambda p: p["val"])["name"]

    mine, part, dropped, added = trade(["M05"], ["T10", "T11", "T12"], ["M00"], pick_drop=pick)
    assert dropped[4] == ["M00", "M16"] and len(calls) == 1                     # M00 covers one of two spots
    assert calls[0] == (len(part), {"T10", "T11", "T12"}) and added[7] == ["FA0", "FA1"]   # partner final first
    mine, part, dropped, added = trade(["M05"], ["T10"], ["M00"])               # a drop that isn't needed
    assert dropped[4] == ["M00"] and added[4] == ["FA0"]                        # refills to the old count

    mine, part, dropped, added = trade(["M05", "M06"], ["T10"], ["M00"], fas=FAS[:1])
    assert added[4] == ["FA0"]                           # needs two free agents, the pool has one: takes it, stops
    mine, part, dropped, added = trade(["M05"], ["T10", "T11", "T12"], pick_drop=lambda ros, part, keep: None)
    assert dropped[4] == [] and len(mine) == 19          # nobody to drop: stops instead of failing


def test_best_drop_tries_my_five_lowest_and_keeps_the_most_category_wins():
    L = RosterLeague()
    L.sim_team = lambda team, players, n: (np.array([frozenset(players)] * n, dtype=object), {})
    L.season_results = lambda T, n: T
    partners = []

    def summary(res):
        partners.append(res[7][0])
        return {"exp_cats_won": float("M02" not in res[4][0])}

    L.my_summary = summary
    T0 = {t: np.array([frozenset()] * 10, dtype=object) for t in (4, 7)}
    mine, part = L.base()[4], {"T01": {"name": "T01", "val": 1.0}}
    pick = te.best_drop(L, T0, 7, 3)
    assert pick(mine, part, set()) == "M02"
    assert partners and all(p == frozenset(part) for p in partners)             # partner simulated as given
    L.my_summary = lambda res: {"exp_cats_won": float("M07" not in res[4][0])}  # M07 isn't among the 5 lowest
    assert pick(mine, part, {"M00"}) == "M01"            # M01-M05 tie: the lowest value goes


def test_a_trades_drop_counts_later_value_and_spares_franchise_players():
    later = {"M00": float("inf"), "M01": 50.0, "T00": float("inf")}
    _, _, dropped, _ = trade(["M05"], ["T10", "T11", "T12"], later=later)
    assert dropped[4] == ["M02", "M03"]                                         # was M00, M01
    _, _, dropped, _ = trade(["M03", "M04"], ["T05"], later=later)
    assert dropped[7] == ["T01"]                                                # the partner's franchise players too
    L = RosterLeague()
    L.sim_team = lambda team, players, n: (np.array([frozenset(players)] * n, dtype=object), {})
    L.season_results, tried = (lambda T, n: T), []
    L.my_summary = lambda res: tried.append(res[4][0]) or {"exp_cats_won": 0.0}
    T0 = {t: np.array([frozenset()] * 10, dtype=object) for t in (4, 7)}
    assert te.best_drop(L, T0, 7, 3, later)(L.base()[4], {}, set()) == "M02" and all("M00" in x for x in tried)


def test_parse_alt_reads_several_drops():
    assert te.parse_alt("Jaylen Brown > Trae Young, James Harden / Klay Thompson, Al Horford") == (
        ["Jaylen Brown"], ["Trae Young", "James Harden"], ["Klay Thompson", "Al Horford"])
    assert te.parse_alt("A, B > C") == (["A", "B"], ["C"], [])
