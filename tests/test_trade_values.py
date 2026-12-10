"""analysis/trade_values.py (the dashboard's Trade page) and the trade_eval pieces it uses. Offline: stub models."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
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
         "fantasy_team_id": 4, "injury_status": "ACTIVE", "espn_rating": 3.456, "roster_as_of": "2026-12-10"},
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
    assert a["gp"] == 20 and a["age"] == 25 and a["games_share"] == 0.75 and a["gp_rate_3y"] == 0.7
    assert a["now"] == tv.zvec(zz(0.5)) and a["talent"] == tv.zvec(zz(0.25))
    assert len(a["dynasty"]) == 5 and a["dynasty"][1] == {"age": 26, "g": 0.7, "z": tv.zvec(zz(-0.75))}
    assert b["now"] is None and b["gp"] == 0 and b["gp_rate_3y"] is None and b["talent"] is not None   # hasn't played
    assert c["nba_player_id"] is None and c["talent"] is None and c["dynasty"] is None and c["fantasy_team_id"] is None
    assert c["positions"] == []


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
