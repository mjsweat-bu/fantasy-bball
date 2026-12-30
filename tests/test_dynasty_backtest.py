"""analysis/dynasty_backtest.py: the comparison of promised and real long-term value (offline, on a toy table)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import dynasty_backtest as db  # noqa: E402


def table():
    rows = [  # player, rostered, five, future, promised, real
        (1, True, 3.0, 2.0, 1.0, 1.5), (2, True, 3.2, 2.2, 1.0, 0.5), (3, True, 9.0, 8.5, 4.0, 4.0),
        (4, False, 2.5, 2.1, 1.0, 0.4), (5, False, 0.0, 0.0, 0.0, 0.2), (6, False, 0.4, 0.2, 0.1, 0.0)]
    return pd.DataFrame([dict(season=2023, day="2022-12-29", player=p, rostered=r, regular=True, five=v, future=f, promised=a, real=b)
                         for p, r, v, f, a, b in rows])


def test_by_promise_splits_rostered_and_free():
    b = db.by_promise(table())
    assert b.loc[(True, "1.8 to 3"), "real"] == 1.0 and b.loc[(True, "1.8 to 3"), "n"] == 2
    assert b.loc[(False, "0 to 0.01"), "real"] == 0.2 and b.loc[(True, "8 to 99"), "promised"] == 4.0


def test_same_promise_compares_like_with_like():
    free, rostered = db.same_promise(table(), 1.8)          # the 8.5-point star has no free agent like him: left out
    assert free == pytest.approx(0.4) and rostered == pytest.approx(1.0)


def test_interval_resamples_players():
    t = pd.concat([table()] * 3)
    mid, lo, hi = db.interval(t[t.rostered], "real", "promised", boot=200)
    assert mid == pytest.approx(1.0) and lo <= mid <= hi


def test_stash_record_counts_each_player_once():
    t = pd.concat([table(), table().assign(day="2023-01-29")])
    r = db.stash_record(t, {2024: {4, 5}}, n=1)
    assert r.loc[True, "size"] == 1 and r.loc[True, "mean"] == 1.0
    assert r.loc[False, "size"] == 2 and r.loc[False, "mean"] == 0.5       # player 5; a player with no value is never listed


def test_stash_record_lists_an_injured_player_but_compares_with_regulars():
    t = table()
    t.loc[t.player.isin([4, 5]), "regular"] = False          # 4: the most long-term value, but hurt; 5: hurt, no value
    r = db.stash_record(t, {2024: {4}}, n=1)
    assert r.loc[True, "size"] == 1 and r.loc[True, "mean"] == 1.0
    assert r.loc[False, "size"] == 1                         # only player 6: 5 isn't somebody a team might pick up
