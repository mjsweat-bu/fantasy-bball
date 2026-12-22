"""Tests for analysis/similar_players.py (the Trade page's lookalikes): offline."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "analysis"), str(ROOT / "src")]

import similar_players as sp  # noqa: E402

RNG = np.random.default_rng(0)
BASE = dict(pts=14, reb=5, ast=3, stl=0.9, blk=0.6, tov=1.6, fg3m=1.6, fgm=5, fga=11, ftm=2.4, fta=3, minutes=27)
SPREAD = dict(pts=5, reb=2, ast=1.8, stl=0.3, blk=0.4, tov=0.6, fg3m=0.8, fgm=1, fga=2, ftm=1, fta=1.1, minutes=3)


def league(n=60, games=3):
    """n players (ids 100..), `games` identical projected games each."""
    lines = [{k: max(v + SPREAD[k] * RNG.normal(), 0.05) for k, v in BASE.items()} for _ in range(n)]
    return pd.DataFrame([{"espn_player_id": 100 + i, "game_date": f"2026-12-{23 + g}", **x}
                         for i, x in enumerate(lines) for g in range(games)])


def zframe(rows):
    Z = pd.DataFrame(rows, columns=["z_" + c for c in sp.UI], dtype=float)
    return Z.assign(rank=range(1, len(Z) + 1))


def test_shape_match_ignores_level_and_scale():
    star = np.array([3, 1, 2, 0, 1, -1, -2, 1, 2.0])
    M = sp.shape_match(zframe([star, star * 0.4 - 1, -star, np.full(9, 0.5)]))
    assert M[0, 1] == pytest.approx(1)              # a cheaper version of the same player
    assert M[0, 2] == pytest.approx(-1)             # the opposite player
    assert (M[3] == 0).all()                        # a flat profile matches no one
    assert np.allclose(M, M.T)


def test_profiles_average_games_rank_by_value_and_drop_low_minutes():
    df = league()
    df.loc[df.espn_player_id == 100, "minutes"] = [14, 15, 15]              # 14.7 on average
    df.loc[df.espn_player_id == 101, "pts"] = [10, 20, 30]
    Z = sp.profiles(df)
    assert 100 not in Z.index and len(Z) == 59
    assert Z.loc[101, "PTS"] == pytest.approx(20)
    assert list(Z["rank"]) == list(range(1, 60)) and Z.z9.is_monotonic_decreasing


def test_payload_lists_matches_best_first_over_the_threshold():
    p = sp.payload(league(), "3")
    P = p["players"]
    assert p["version"] == "3" and p["note"] is None and p["min_match"] == sp.MIN_MATCH and len(P) == 60
    assert any(v["like"] for v in P.values())
    for pid, v in P.items():
        m = [x for _, x in v["like"]]
        assert len(v["z"]) == 9 and m == sorted(m, reverse=True)
        assert all(x >= sp.MIN_MATCH - 5e-4 for x in m)
        assert int(pid) not in [i for i, _ in v["like"]] and v["nearest"][0] != int(pid)
        if m:
            assert v["nearest"] == v["like"][0]
        else:
            assert v["nearest"][1] < sp.MIN_MATCH


def test_payload_never_offers_players_below_max_rank():
    P = sp.payload(league(), min_match=-1, max_rank=10)["players"]
    top = {int(i) for i, v in P.items() if v["rank"] <= 10}
    assert len(P) == 60                                                     # everyone can still be looked up
    assert all({i for i, _ in v["like"]} == top - {int(pid)} for pid, v in P.items())


def test_payload_with_nobody_to_compare_has_no_nearest():
    p = sp.payload(league(), max_rank=0)
    assert all(v["nearest"] is None and v["like"] == [] for v in p["players"].values())


def test_fit_vectors_cover_low_minute_players_and_skip_unknown_ones():
    df = league()
    df.loc[df.espn_player_id == 100, "minutes"] = 8
    f = sp.fit_vectors(SimpleNamespace(rows=df), [100, 101, 999])
    assert set(f["players"]) == {"100", "101"} and len(f["pool"]) == 60 and len(f["players"]["100"]) == 9
    assert f["players"]["101"] in f["pool"] and sp.fit_vectors(None, [100]) is None


def test_build_without_projections_gives_the_reason():
    out = sp.build(None, "ml.player_projections is stale")
    assert out["players"] == {} and out["note"] == "ml.player_projections is stale" and out["min_match"] == sp.MIN_MATCH
    assert sp.build(SimpleNamespace(rows=league(), version=3))["version"] == "3"
