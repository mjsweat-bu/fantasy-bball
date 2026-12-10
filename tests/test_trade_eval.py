"""analysis/trade_eval.py: swapping the cached current season for fresh lines. No database."""
import sys
from pathlib import Path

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
