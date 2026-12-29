"""analysis/trade_values.py (the dashboard's Trade page) and the trade_eval pieces it uses. Offline: stub models."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import dynasty  # noqa: E402
import trade_eval as te  # noqa: E402
import trade_values as tv  # noqa: E402


def zz(base):
    """A zrows-like dict: z_<cat> = base + i, z9 / zT sums."""
    z = {"z_" + c: base + i for i, c in enumerate(te.CATS)}
    z["z9"] = sum(z.values())
    z["zT"] = z["z_PTS"] + z["z_AST"]
    return z


class StubModel:
    """Just what trade_values.payload / player_entry read from a trade_eval.Model."""
    season = 2027

    def __init__(self):
        rows = [{"PLAYER_ID": 1, "season": 2027, "GP": 20}, {"PLAYER_ID": 2, "season": 2026, "GP": 60}]
        self.A = pd.DataFrame(rows)
        Z = pd.DataFrame([{"PLAYER_ID": 1, "season": 2027, **zz(0.5)}, {"PLAYER_ID": 3, "season": 2027, **zz(-1.0)},
                          {"PLAYER_ID": 2, "season": 2026, **zz(9.0)}])
        self.Z = Z

    def line(self, pid, s):
        r = self.A[(self.A.PLAYER_ID == pid) & (self.A.season == s)]
        return None if r.empty else r.iloc[0]

    def talent(self, pid):
        return (pd.Series({"PTS": 1.0}), 25) if pid in (1, 2) else (None, None)

    def durability(self, pid, age):
        return (0.7, 0.75) if pid == 1 else (np.nan, 0.8)

    def z(self, line):
        return zz(0.25)

    def projection(self, pid, years=5):
        return [{"season": self.season + k, "age": 25 + k, "games_frac": 0.75 - 0.05 * k, "z": zz(0.25 - k)} for k in range(years)]


def test_zvec_is_in_dashboard_order():
    assert list(tv.UI.values()) == ["PTS", "REB", "AST", "3PM", "STL", "BLK", "TO", "FG%", "FT%"]
    z = zz(0.0)
    assert tv.zvec(z) == [z["z_" + c] for c in ["PTS", "REB", "AST", "FG3M", "STL", "BLK", "TOV", "FG", "FT"]]


def test_payload_shape():
    players = pd.DataFrame([
        {"espn_player_id": 10, "nba_player_id": 1, "player_name": "Starter", "nba_team": "BOS", "positions": "PG,SG",
         "fantasy_team_id": 4, "injury_status": "ACTIVE", "espn_rating": 3.456, "adp": 28.84, "pct_owned": 99.6,
         "roster_as_of": "2026-12-10"},
        {"espn_player_id": 20, "nba_player_id": 2, "player_name": "Hurt Vet", "nba_team": "LAL", "positions": "C",
         "fantasy_team_id": 7, "injury_status": "OUT", "espn_rating": None, "roster_as_of": "2026-12-10"},
        {"espn_player_id": 30, "nba_player_id": None, "player_name": "No Match", "nba_team": None, "positions": None,
         "fantasy_team_id": None, "injury_status": None, "espn_rating": 0.0, "roster_as_of": None},
    ])
    p = tv.payload(StubModel(), players, 2027, ages_missing=7, games_through="2026-12-08")
    assert p["years"] == [2027, 2028, 2029, 2030, 2031] and p["cats"][3] == "3PM"
    assert p["pool_size"] == te.POOL and p["ages_missing"] == 7 and p["roster_as_of"] == "2026-12-10"
    assert len(p["pool"]) == 2 and all(len(z) == 9 for z in p["pool"])          # this season's rows only
    a, b, c = p["players"]
    assert a["positions"] == ["PG", "SG"] and a["fantasy_team_id"] == 4 and a["espn_rating"] == 3.46
    assert a["adp"] == 28.8 and a["pct_owned"] == 100 and b["adp"] is None
    assert a["gp"] == 20 and a["age"] == 25 and a["games_share"] == 0.75 and a["gp_rate_3y"] == 0.7
    assert a["now"] == tv.zvec(zz(0.5)) and a["talent"] == tv.zvec(zz(0.25))
    assert len(a["dynasty"]) == 5 and a["dynasty"][1] == {"age": 26, "g": 0.7, "z": tv.zvec(zz(-0.75))}
    assert b["now"] is None and b["gp"] == 0 and b["gp_rate_3y"] is None and b["talent"] is not None   # hasn't played
    assert c["nba_player_id"] is None and c["talent"] is None and c["dynasty"] is None and c["fantasy_team_id"] is None
    assert c["positions"] == []
    assert "franchise" not in a                                                    # without long-term values
    dyn = dynasty.Values(rank={20: 5}, future={20: 7.123, 10: 1.0}, owned={10: 10.0})
    a, b, c = tv.payload(StubModel(), players, 2027, dyn=dyn)["players"]
    assert (a["franchise"], a["future"], b["franchise"], b["future"], c["franchise"], c["future"]) == (False, 1.0, True, 7.12, False, 0.0)


def test_fast_lines_matches_model_line():
    A = pd.DataFrame({"PLAYER_ID": [1, 1, 2, 1], "season": [2026, 2027, 2027, 2027], "GP": [50, 10, 5, 99]})
    m = SimpleNamespace(A=A)
    slow = {k: te.Model.line(m, *k) for k in [(1, 2026), (1, 2027), (2, 2027), (3, 2027)]}
    tv.fast_lines(m)
    for k, r in slow.items():
        got = m.line(*k)
        assert (got is None and r is None) or got.equals(r)
    assert m.line(1, 2027).GP == 10                                              # first match, like iloc[0]


def test_dynasty_is_projection_minus_replacement():
    stub = SimpleNamespace(season=2027, PP={2027: {"repl9": -3.0, "replT": 1.0}},
                           projection=lambda pid, years: StubModel().projection(pid, years))
    rows = te.Model.dynasty(stub, 1, "X", "GET")
    assert [r["season"] for r in rows] == [2027, 2028, 2029, 2030, 2031]
    r0 = rows[0]
    assert r0["VAR9"] == max(zz(0.25)["z9"] + 3.0, 0) * 0.75
    assert r0["VART"] == max(zz(0.25)["zT"] - 1.0, 0) * 0.75
    assert rows[4]["VART"] == 0                                                  # below replacement counts 0


def test_team_cat_results_orients_each_matchup():
    # 2 weeks left; team 1 plays 2 then 3. LINE totals: team 1 has more of everything than 2, less than 3
    W, n = 2, len(te.LINE)
    T = {1: np.full((4, W, n), 10.0), 2: np.full((4, W, n), 5.0), 3: np.full((4, W, n), 20.0)}
    L = SimpleNamespace(cur_mp=16, n_reg=17, schedule={16: [(1, 2)], 17: [(3, 1)]})
    r = tv.team_cat_results(L, T, 1)
    assert r.shape == (4, 2, 9)
    assert (r[:, 0, :6] == 1).all() and (r[:, 0, 6] == -1).all()                 # more TO loses
    assert (r[:, 1, :6] == -1).all() and (r[:, 1, 6] == 1).all()
    assert (r[..., 7:] == 0).all()                                               # same FG% / FT% ties


# ---------------------------------------------------------------- roster spots (real rosters, league limit)
def test_roster_limit_sums_every_lineup_slot():
    league = {"settings": {"rosterSettings": {"lineupSlotCounts": {"0": 1, "1": 1, "2": 1, "3": 1, "4": 1, "5": 0,
                                                                   "11": 2, "12": 9, "13": 2}}}}
    assert tv.roster_limit(league) == 18


def test_trade_deadline_is_an_iso_time_or_none():
    league = {"settings": {"tradeSettings": {"deadlineDate": 1802710800000}}}
    assert te.trade_deadline(league) == "2027-02-15T17:00:00+00:00"
    assert te.trade_deadline({"settings": {}}) is None and te.trade_deadline({"settings": {"tradeSettings": {"deadlineDate": 0}}}) is None


def test_roster_moves_counts_real_spots():
    assert tv.roster_moves(18, 1, 1, 18) == (0, 0)      # 1-for-1 (even if the one sent can't be simulated)
    assert tv.roster_moves(18, 1, 2, 18) == (1, 0)      # full roster takes back one more: one drop
    assert tv.roster_moves(16, 1, 2, 18) == (0, 0)      # open spots absorb the extra player
    assert tv.roster_moves(17, 1, 3, 18) == (1, 0)      # one open spot, two extra players
    assert tv.roster_moves(18, 2, 1, 18) == (0, 1)      # sends more: refill to the old count
    assert tv.roster_moves(16, 2, 1, 18) == (0, 1)      # refill to 16, not to the limit
    assert tv.roster_moves(18, 2, 2, 18) == (0, 0)      # 1-for-2 with the chosen drop in n_out: full, no refill
    assert tv.roster_moves(19, 1, 1, 18) == (1, 0)      # already over the limit: drop to it, never refill too


class StubLeague:
    """Enough of trade_eval.League for simulate_trade: team 4 (mine) has 18 players, one of whom ('Hurt')
    the simulation can't use; team 7 has 16."""
    my_team, cur_mp, n_reg = 4, 1, 1
    schedule = {1: [(4, 7)]}
    names = {4: "Me", 7: "Them"}

    def __init__(self):
        mine = [f"M{i}" for i in range(17)] + ["Hurt"]
        theirs = [f"T{i}" for i in range(16)]
        self.rosters = pd.DataFrame({"team_id": [4] * 18 + [7] * 16, "player_name": mine + theirs})
        self.skipped = []

    def player(self, r, form_only, my_targets):
        if r.player_name == "Hurt":
            self.skipped.append(("Hurt", "no games this season"))
            return None
        v = float(r.player_name[1:])
        return {"name": r.player_name, "val": v, "val_targets": v}

    def inputs(self, form_only):
        return {t: {p["name"]: p for p in (self.player(r, form_only, t == 4) for _, r in g.iterrows()) if p}
                for t, g in self.rosters.groupby("team_id")}

    def free_agents(self, form_only, exclude=()):
        return [{"name": f"FA{i}", "val": 0.0, "val_targets": 0.0} for i in range(5)]

    def sim_team(self, team, players, sims):
        return np.zeros((sims, 1, len(te.LINE))), {}

    def season_results(self, T, sims):
        return {}

    def summary(self, res, team):
        return {"P(playoffs)": 0.5, "P(title)": 0.1, "final_wins": 8.0}


def test_simulate_trade_uses_real_roster_spots():
    run = lambda give, get, drops=(): tv.simulate_trade(StubLeague(), give, get, 7, list(drops), 2)["talent"]
    r = run(["Hurt"], ["T5"])                           # give away a player the sim skips: still 1-for-1
    assert r["dropped"] == {"me": [], "partner": []} and r["added"] == {"me": [], "partner": []}
    assert r["left_out"] == ["Hurt (no games this season)"]
    r = run(["M3"], ["T5", "T6"])                       # full roster takes back two for one: lowest value goes
    assert r["dropped"]["me"] == ["M0"] and r["added"]["me"] == []
    assert r["dropped"]["partner"] == [] and r["added"]["partner"] == ["FA0"]   # 16 -> 15: refill to 16
    r = run(["M3"], ["T5", "T6"], ["M9"])               # my chosen drop instead
    assert r["dropped"]["me"] == ["M9"] and r["added"]["me"] == []
    r = run(["M3", "M4"], ["T5"])                       # partner at 16 absorbs two for one: no drop
    assert r["dropped"]["partner"] == [] and r["added"]["me"] == ["FA0"]


# ---------------------------------------------------------------- the ages cache must cover the seasons
def test_check_ages_cache(tmp_path):
    f = tmp_path / "ages.csv"
    pd.DataFrame({"season": [2019, 2026, 2027]}).to_csv(f, index=False)
    tv.check_ages_cache(2019, 2027, f)                   # covered: no error
    try:
        tv.check_ages_cache(2020, 2028, f)               # the rollover: would need stats.nba.com
    except tv.StaleCache as e:
        assert "--refresh-ages" in str(e) and "data/nba_player_seasons.csv" in str(e)
    else:
        raise AssertionError("expected StaleCache")
    try:
        tv.check_ages_cache(2019, 2027, tmp_path / "missing.csv")
    except tv.StaleCache:
        pass
    else:
        raise AssertionError("expected StaleCache")
