"""analysis/roster_backtest.py: scoring a move on what really happened (offline)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")          # fbb.ml's imports (not in the slim install)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import roster_backtest as bt  # noqa: E402
import roster_report as rr  # noqa: E402

LINE = rr.LINE


def stat(**kw):
    return np.array([float({**dict(PTS=10, REB=4, AST=2, STL=1, BLK=1, FG3M=1, TOV=1, FGM=4, FGA=8, FTM=1, FTA=2), **kw}[c]) for c in LINE])


def test_replay_starts_the_best_who_played_and_counts_category_wins():
    o = rr.Outlook({}, {1: 5.0, 2: 1.0, 3: 0.0}, {i: {"C"} for i in (1, 2, 3)}, [rr.Week(1, [0, 1], []), rr.Week(2, [2], [])])
    # three centers for C + 2 UT: everybody starts; a player who sat out (no row) gives nothing
    actual = {(1, 0): stat(), (2, 0): stat(), (3, 1): stat(PTS=30)}
    opp = [stat(PTS=49) , stat()]
    won = bt.replay(o, actual, [1, 2, 3], opp)
    # week 1: 50-49 PTS and REB AST STL BLK 3PM won, TO lost (3-1), FG% and FT% tied = 7; week 2: nobody played:
    # only turnovers won (0-1)
    assert won == pytest.approx((7 + 1) / 2)
    assert bt.replay(o, actual, lambda d: [3] if d == 1 else [], opp) < won


def test_season_lines_never_read_the_decision_day_or_later():
    pg = pd.DataFrame([dict(season=2026, nba_player_id=1, player_name="A", game_date=pd.Timestamp("2026-01-01") + pd.Timedelta(days=d),
                            minutes=30.0 if d != 2 else 0.0, **{c: float(d) for c in bt.B.COLS.values()}) for d in range(6)])
    x = bt.season_lines(pg, 2026, pd.Timestamp("2026-01-05"))
    assert x.GP[0] == 3 and x.PTS[0] == pytest.approx((0 + 1 + 3) / 3)          # not the DNP, not Jan 5 or 6
    assert bt.season_lines(pg, 2026, pd.Timestamp("2026-01-05"), last=2).PTS[0] == 2


def test_interval_brackets_the_mean_and_handles_no_rows():
    rng = np.random.default_rng(0)
    week = np.repeat(np.arange(12), 12)
    m, lo, hi = bt.ci(rng.normal(0.1, 0.4, len(week)), week)
    assert lo < m < hi and np.isnan(bt.ci([], [])[0])


def test_training_seasons_are_refused():
    with pytest.raises(SystemExit):
        bt.main(["--season", "2024"])


def test_the_tracked_ages_file_is_only_read():
    """te.load_player_seasons re-downloads and overwrites it when asked for seasons it lacks."""
    src = (ROOT / "analysis" / "roster_backtest.py").read_text(encoding="utf-8")
    assert "te.load_player_seasons(" not in src and "to_csv(te." not in src
