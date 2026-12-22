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
