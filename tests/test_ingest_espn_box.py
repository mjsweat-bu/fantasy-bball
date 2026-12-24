"""fbb.ingest_espn_box: slim ESPN's /summary response to the box score and read it in core.player_games' columns.
Offline: a trimmed copy of a real response (game 401910151, PHX @ MEM 2026-12-20: two players and one DNP per
side), no database, no network."""
import copy, json
from pathlib import Path

import pytest

from fbb import ingest_espn_box as box
from fbb import validate

FIXTURE = Path(__file__).parent / "fixtures" / "espn_summary_401910151.json"


@pytest.fixture
def summary():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_slim_keeps_header_and_box_score_only(summary):
    g = box.slim(summary)
    assert set(g) == {"id", "date", "season", "status", "competitors", "players"}
    assert g["id"] == "401910151" and g["date"] == "2026-12-20T21:00Z"
    assert g["season"] == {"year": 2027, "type": 2}
    assert g["status"] == {"name": "STATUS_FINAL", "completed": True}
    home = next(c for c in g["competitors"] if c["homeAway"] == "home")
    assert home == {"homeAway": "home", "winner": False, "score": "96", "team": {"id": "29", "abbreviation": "MEM"}}
    assert "plays" not in json.dumps(g) and "headshot" not in json.dumps(g) and "links" not in json.dumps(g)


def test_slim_zips_stats_with_their_names(summary):
    g = box.slim(summary)
    phx = next(s for s in g["players"] if s["team"]["id"] == "21")
    bridges = next(a for a in phx["athletes"] if a["athlete"]["id"] == "4066383")
    assert bridges["athlete"] == {"id": "4066383", "displayName": "Miles Bridges"}
    assert bridges["stats"] == {"MIN": "38", "PTS": "19", "FG": "7-13", "3PT": "2-5", "FT": "3-4", "REB": "6",
                                "AST": "1", "TO": "1", "STL": "2", "BLK": "0", "OREB": "1", "DREB": "5",
                                "PF": "1", "+/-": "-3"}
    assert bridges["starter"] is True and bridges["didNotPlay"] is False
    dnp = next(a for a in phx["athletes"] if a["didNotPlay"])
    assert dnp["stats"] == {}


def test_slim_reads_by_name_not_position(summary):
    # ESPN reordering its columns must not shift the values
    block = summary["boxscore"]["players"][0]["statistics"][0]
    order = list(reversed(range(len(block["names"]))))
    block["names"] = [block["names"][i] for i in order]
    for a in block["athletes"]:
        if a["stats"]:
            a["stats"] = [a["stats"][i] for i in order]
    assert box.slim(summary)["players"][0]["athletes"][0]["stats"]["PTS"] == "19"


def test_is_final(summary):
    assert box.is_final(box.slim(summary))
    live = copy.deepcopy(summary)
    live["header"]["competitions"][0]["status"]["type"].update(name="STATUS_IN_PROGRESS", completed=False)
    assert not box.is_final(box.slim(live))
    empty = copy.deepcopy(summary)          # final, but ESPN has no box score yet
    for side in empty["boxscore"]["players"]:
        for a in side["statistics"][0]["athletes"]:
            a["stats"] = []
    assert not box.is_final(box.slim(empty))
    assert not box.is_final(box.slim({"header": {"competitions": [{"status": {"type": {"completed": True}}}]}}))


def test_player_rows_drop_dnps_and_parse_every_stat(summary):
    rows = box.player_rows(box.slim(summary))
    assert len(rows) == 4                    # 3 per side in the fixture, one of them a DNP
    coward = next(r for r in rows if r["espn_player_id"] == 4903027)
    assert coward == {"espn_player_id": 4903027, "team_id": 29, "minutes": 36, "pts": 31, "reb": 6, "oreb": 0,
                      "dreb": 6, "ast": 3, "stl": 1, "blk": 1, "tov": 6, "fgm": 11, "fga": 25, "fg3m": 7,
                      "fg3a": 14, "ftm": 2, "fta": 2, "pf": 1, "plus_minus": -4}
    murray = next(r for r in rows if r["espn_player_id"] == 4594326)
    assert murray["plus_minus"] == 7         # '+7'
    for r in rows:                           # the same identities core.player_games' check enforces
        assert r["pts"] == 2 * r["fgm"] + r["fg3m"] + r["ftm"]
        assert r["reb"] == r["oreb"] + r["dreb"]


def test_made_attempted():
    assert box.made_attempted("7-13") == (7, 13)
    assert box.made_attempted("0-0") == (0, 0)


def test_games_sql_skips_games_stats_nba_has():
    sql = box.GAMES_SQL
    assert "raw.nba_game_logs" in sql and "NOT EXISTS" in sql
    assert "core.nba_team_abbrev(pt.abbrev)" in sql                  # stats.nba.com abbreviations (PHI/PHX)


def test_validate_has_fallback_checks():
    names = {c.name for c in validate.CHECKS if c.table in ("core.espn_box_scores", "core.player_games")}
    assert "one row per player per date across sources" in names
    assert "fallback players map to an NBA player id" in names
    assert any("both list the same players" in n for n in names)
    assert any(n.startswith("latest season: box scores") for n in names)


def test_refresh_never_fails_on_the_loaders(monkeypatch, capsys):
    pytest.importorskip("nba_api")      # fbb.refresh imports the loaders; not in the slim install
    from fbb import ingest_nba, refresh

    def blocked(argv):
        raise ingest_nba.Unavailable("stats.nba.com kept failing for 2027 Regular Season")
    monkeypatch.setattr(ingest_nba, "main", blocked)
    monkeypatch.setattr(box, "main", lambda argv: (_ for _ in ()).throw(RuntimeError("ESPN answered 403")))
    refresh.load_nba(2027, fallback=True)
    refresh.load_espn_box(2027)
    out = capsys.readouterr().out
    assert "WARN  NBA game logs not loaded: Unavailable" in out
    assert "WARN  ESPN box scores not loaded: RuntimeError: ESPN answered 403" in out


def test_refresh_fails_on_nba_errors_without_fallback_or_that_are_bugs(monkeypatch):
    pytest.importorskip("nba_api")
    from fbb import ingest_nba, refresh

    monkeypatch.setattr(ingest_nba, "main", lambda argv: (_ for _ in ()).throw(ingest_nba.Unavailable("blocked")))
    with pytest.raises(ingest_nba.Unavailable):
        refresh.load_nba(2024, fallback=False)       # --history / past season: no ESPN fallback behind it
    monkeypatch.setattr(ingest_nba, "main", lambda argv: (_ for _ in ()).throw(KeyError("GAME_DATE")))
    with pytest.raises(KeyError):
        refresh.load_nba(2027, fallback=True)        # a bug, not a block


def test_player_games_fallback_rule():
    """core.player_games takes a whole game from ESPN only while stats.nba.com lacks it, mapped players only."""
    sql = (Path(__file__).resolve().parents[1] / "sql" / "build" / "09_core_player_games.sql").read_text(encoding="utf-8")
    flat = " ".join(sql.split())
    # in_nba_logs is per game: the home team on that date in raw.nba_game_logs, same season
    assert ("LEFT JOIN logged l ON l.season = h.season AND l.game_date = h.game_date "
            "AND l.team = core.nba_team_abbrev(ht.abbrev)") in flat
    assert "l.team IS NOT NULL AS in_nba_logs" in flat
    # the fallback rows: games stats.nba.com doesn't have, players with an NBA id
    assert "FROM core.espn_box_scores e" in flat
    assert "WHERE NOT e.in_nba_logs AND e.nba_player_id IS NOT NULL;" in flat
    assert flat.count("UNION ALL") >= 1
    # one row per game and player across both sources
    assert "ALTER TABLE core.player_games ADD PRIMARY KEY (game_id, nba_player_id);" in flat
