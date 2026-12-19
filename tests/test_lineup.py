"""analysis/lineup.py: player lines from the served model projections, the blend fallback (offline)."""
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import lineup as lu  # noqa: E402
from fbb import league  # noqa: E402

from fbb.ml.projections import Projections  # noqa: E402

SEASON = 2027
DAY = dt.date(2026, 12, 18)


def entry(pid, name, injury="ACTIVE", slot=0, pts=10.0):
    avg = {lu.STAT_ID[c]: v for c, v in zip(lu.LINE, [pts, 4, 3, 1, 0.5, 1, 1.5, 4, 9, 2, 2.5])}
    stats = [{"seasonId": SEASON, "statSourceId": 0, "statSplitTypeId": 0, "averageStats": avg, "stats": {"42": 10}}]
    return {"lineupSlotId": slot, "playerPoolEntry": {"player": {
        "id": pid, "fullName": name, "proTeamId": 1, "injuryStatus": injury, "eligibleSlots": [0, 11],
        "stats": stats}}}


def proj():
    line = {"pts": 30.0, "reb": 5.0, "ast": 4.0, "stl": 1.0, "blk": 1.0, "tov": 2.0, "fg3m": 3.0, "fgm": 11.0,
            "fga": 10.0, "ftm": 5.0, "fta": 6.0}                       # fgm > fga on purpose: capped
    rows = pd.DataFrame([{"espn_player_id": 1, "game_date": DAY, "p_play": 0.8, "minutes": 34.0, **line},
                         {"espn_player_id": 2, "game_date": DAY, "p_play": 0.9, "minutes": 30.0, **line}])
    return Projections(rows, "3", pd.Timestamp("2026-12-18T10:00Z"))


def test_roster_takes_model_lines_and_falls_back_per_player():
    team = {"roster": {"entries": [entry(1, "Model Guy"), entry(2, "Hurt Guy", injury="DAY_TO_DAY"),
                                   entry(3, "Blend Guy", pts=12.0), entry(1, "On IR", slot=lu.IR_SLOT)]}}
    r = {p["name"]: p for p in lu.roster(team, SEASON, {}, proj(), DAY)}
    m = r["Model Guy"]
    assert m["source"] == "model" and m["line"][lu.I["PTS"]] == 30.0 and m["p_play"] == 0.8
    assert m["line"][lu.I["FGM"]] == m["line"][lu.I["FGA"]] == 10.0
    assert r["Hurt Guy"]["p_play"] == league.PLAY_PROB["DAY_TO_DAY"]                             # DTD caps the model's 0.9
    assert r["Blend Guy"]["source"] == "blend" and r["Blend Guy"]["line"][lu.I["PTS"]] == 12.0
    assert r["Blend Guy"]["p_play"] == league.PLAY_PROB["ACTIVE"]
    assert r["On IR"]["p_play"] == 0.0                                  # IR never plays
    blend = {p["name"]: p for p in lu.roster(team, SEASON, {}, None, DAY)}
    assert blend["Model Guy"]["source"] == "blend" and blend["Model Guy"]["line"][lu.I["PTS"]] == 10.0
    assert lu.roster(team, SEASON, {"Model Guy": 0.3}, proj(), DAY)[0]["p_play"] == 0.3   # --avail wins


def test_load_projections_falls_back_to_the_blend(capsys):
    assert lu.load_projections("blend") == (None, "blend (--proj blend)")
    p, note = lu.load_projections("model", load=lambda: (None, "ml.player_projections is stale (40 h)"))
    assert p is None and "fallback" in note and "stale" in capsys.readouterr().err
    pr = proj()
    p, note = lu.load_projections("model", load=lambda: (pr, pr.label))
    assert p is pr and note.startswith("model fbb-projection v3")
