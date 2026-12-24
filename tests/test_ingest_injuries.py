"""fbb.ingest_injuries: ESPN player pool -> raw.espn_injury_daily rows, and the one-row-per-day merge.
Offline: small made-up payloads in ESPN's shape, no database, no network."""
import itertools
from datetime import date, datetime, timezone

import pytest

from fbb import ingest_injuries as inj
from fbb import validate

UTC = timezone.utc
PRO_TEAMS = {0: "FA", 2: "BOS", 20: "PHL"}

# kona_player_info entries, trimmed to the keys the parser reads (plus a stat block it must ignore)
POOL = [
    {"id": 3917376, "onTeamId": 4, "status": "ONTEAM",
     "player": {"id": 3917376, "fullName": "Jaylen Brown", "proTeamId": 2, "injuryStatus": "DAY_TO_DAY",
                "injured": False, "active": True, "lastNewsDate": 1765337400000,
                "ownership": {"percentOwned": 99.8, "percentStarted": 92.1},
                "stats": [{"id": "002027", "stats": {"0": 24.0}}]}},
    {"id": 3059318, "onTeamId": 0, "status": "FREEAGENT",
     "player": {"id": 3059318, "fullName": "Joel Embiid", "proTeamId": 20, "injuryStatus": "OUT",
                "injured": True, "active": True, "ownership": {"percentOwned": 41.0, "percentStarted": 0.0}}},
    {"id": 5105565, "onTeamId": 0, "status": "WAIVERS",   # deep free agent: ESPN sends no tag at all
     "player": {"id": 5105565, "fullName": "Deep Bench", "proTeamId": 0, "injured": False, "active": False,
                "ownership": {"percentOwned": 0.02}}},
    {"onTeamId": 0, "status": "FREEAGENT", "player": {"fullName": "No Id"}},   # malformed: skipped
]

# a box-score roster entry's playerPoolEntry: no ownership, no news date
BOX_ENTRY = {"id": 3917376, "onTeamId": 4, "status": "ONTEAM",
             "player": {"id": 3917376, "fullName": "Jaylen Brown", "proTeamId": 2, "injuryStatus": "ACTIVE",
                        "injured": False, "active": True}}


def at(day, hour, minute=0):
    """A UTC capture time."""
    return datetime(2026, 12, day, hour, minute, tzinfo=UTC)


# ---- dates and seasons ----

def test_snapshot_date_is_the_eastern_date():
    assert inj.snapshot_date(at(10, 3, 36)) == date(2026, 12, 9)    # 10:36 PM ET the night before
    assert inj.snapshot_date(at(10, 13, 30)) == date(2026, 12, 10)  # 8:30 AM ET
    summer = datetime(2026, 7, 1, 3, 30, tzinfo=UTC)                  # daylight time: UTC-4
    assert inj.snapshot_date(summer) == date(2026, 6, 30)


def test_snapshot_date_needs_a_timezone():
    with pytest.raises(ValueError):
        inj.snapshot_date(datetime(2026, 12, 10, 12))


def test_in_season_skips_past_seasons_loaded_later():
    nov = datetime(2026, 11, 13, 2, 16, tzinfo=UTC)
    assert inj.in_season(2027, nov)
    assert not inj.in_season(2026, nov)   # 2025-26 reloaded in Nov 2026: tags describe Nov 2026
    assert inj.in_season(2027, datetime(2026, 8, 2, 12, tzinfo=UTC))
    assert inj.in_season(2026, datetime(2026, 7, 31, 12, tzinfo=UTC))


# ---- payload -> rows ----

def test_parse_pool():
    rows = inj.parse_entries(POOL, 2027, at(17, 14), "player_pool", PRO_TEAMS)
    assert [r["espn_player_id"] for r in rows] == [3917376, 3059318, 5105565]   # entry without id dropped
    assert all(set(r) == set(inj.COLS) for r in rows)

    brown, embiid, deep = rows
    assert brown["snapshot_date"] == date(2026, 12, 17)
    assert brown["season"] == 2027 and brown["source"] == "player_pool"
    assert brown["player_name"] == "Jaylen Brown" and brown["pro_team"] == "BOS" and brown["pro_team_id"] == 2
    assert brown["injury_status"] == "DAY_TO_DAY" and brown["injured"] is False and brown["active"] is True
    assert brown["roster_status"] == "ONTEAM" and brown["on_team_id"] == 4
    assert brown["percent_owned"] == 99.8 and brown["percent_started"] == 92.1
    assert brown["last_news_at"] == datetime(2025, 12, 10, 3, 30, tzinfo=UTC)
    assert brown["first_captured_at"] == brown["captured_at"] == at(17, 14)
    assert brown["first_injury_status"] == "DAY_TO_DAY"

    assert embiid["pro_team"] == "PHL"            # ESPN abbreviation, not the NBA's PHI
    assert embiid["injury_status"] == "OUT" and embiid["injured"] is True
    assert embiid["roster_status"] == "FREEAGENT" and embiid["on_team_id"] == 0
    assert embiid["last_news_at"] is None

    assert deep["injury_status"] is None and deep["first_injury_status"] is None
    assert deep["pro_team"] == "FA" and deep["percent_started"] is None


def test_parse_box_score_entry():
    (row,) = inj.parse_entries([BOX_ENTRY], 2027, at(10, 3, 37), "box_scores", PRO_TEAMS)
    assert row["injury_status"] == "ACTIVE" and row["source"] == "box_scores"
    assert row["percent_owned"] is None and row["last_news_at"] is None
    assert row["snapshot_date"] == date(2026, 12, 9)


def test_parse_null_entry_id_falls_back_to_the_player_id():
    # the backfill's jsonb_build_object gives "id": null when the entry has no id
    entry = {"id": None, "onTeamId": 4, "status": "ONTEAM", "player": {**BOX_ENTRY["player"]}}
    (row,) = inj.parse_entries([entry], 2027, at(10, 3, 37), "box_scores", PRO_TEAMS)
    assert row["espn_player_id"] == 3917376
    assert inj.entry_row({"id": None, "player": {"id": None}}, 2027, at(10, 3, 37), "box_scores") is None


def test_parse_without_team_map_leaves_abbrev_empty():
    rows = inj.parse_entries(POOL[:1], 2027, at(17, 14), "player_pool")
    assert rows[0]["pro_team"] is None and rows[0]["pro_team_id"] == 2


# ---- one row per day per player ----

def capture(when, status, source="player_pool"):
    entry = {**POOL[0], "player": {**POOL[0]["player"], "injuryStatus": status}}
    return inj.entry_row(entry, 2027, when, source, PRO_TEAMS)


def test_merge_latest_fills_the_row_first_keeps_the_morning_tag():
    # 8:30 AM, 3 PM, 6:15 PM ET on Dec 17, then a late load after the game
    caps = [capture(at(17, 13, 30), "DAY_TO_DAY"), capture(at(17, 20), "DAY_TO_DAY"),
            capture(at(17, 23, 15), "ACTIVE"), capture(at(18, 4, 50), "OUT")]
    (row,) = inj.merge_rows(caps)
    assert row["snapshot_date"] == date(2026, 12, 17)
    assert row["captured_at"] == at(18, 4, 50) and row["injury_status"] == "OUT"
    assert row["first_captured_at"] == at(17, 13, 30) and row["first_injury_status"] == "DAY_TO_DAY"


def test_merge_is_order_independent():
    caps = [capture(at(17, 13, 30), "DAY_TO_DAY"), capture(at(17, 20), "ACTIVE", "box_scores"),
            capture(at(17, 23, 15), "OUT")]
    results = {tuple(sorted(inj.merge_rows(list(p))[0].items())) for p in itertools.permutations(caps)}
    assert len(results) == 1
    (row,) = inj.merge_rows(caps)
    assert row["injury_status"] == "OUT" and row["first_injury_status"] == "DAY_TO_DAY"


def test_merge_keeps_days_and_players_apart():
    rows = (inj.parse_entries(POOL, 2027, at(17, 14), "player_pool", PRO_TEAMS)
            + inj.parse_entries(POOL, 2027, at(18, 14), "player_pool", PRO_TEAMS)
            + inj.parse_entries(POOL, 2027, at(18, 20), "player_pool", PRO_TEAMS))
    merged = inj.merge_rows(rows)
    assert len(merged) == 6
    assert len({(r["snapshot_date"], r["espn_player_id"]) for r in merged}) == 6
    day18 = [r for r in merged if r["snapshot_date"] == date(2026, 12, 18)]
    assert all(r["captured_at"] == at(18, 20) and r["first_captured_at"] == at(18, 14) for r in day18)


def test_pool_capture_outranks_a_later_box_score_capture():
    # fbb.ingest stores the pool, then fetches box scores seconds later: the box-score player
    # objects (no ownership, no news date) must not replace the pool row
    pool = capture(at(10, 3, 36), "OUT")
    box = inj.entry_row(BOX_ENTRY, 2027, at(10, 3, 37), "box_scores", PRO_TEAMS)
    for order in ([pool, box], [box, pool]):
        (row,) = inj.merge_rows(order)
        assert row["source"] == "player_pool" and row["captured_at"] == at(10, 3, 36)
        assert row["percent_owned"] == 99.8 and row["percent_started"] == 92.1
        assert row["last_news_at"] == datetime(2025, 12, 10, 3, 30, tzinfo=UTC)
        assert row["injury_status"] == "OUT"
        assert row["first_captured_at"] == at(10, 3, 36) and row["first_injury_status"] == "OUT"


def test_box_score_capture_fills_a_day_without_a_pool_row():
    early = inj.entry_row(BOX_ENTRY, 2027, at(10, 3, 37), "box_scores", PRO_TEAMS)
    late = {**early, "captured_at": at(10, 3, 38), "first_captured_at": at(10, 3, 38), "injury_status": "OUT"}
    for order in ([early, late], [late, early]):
        (row,) = inj.merge_rows(order)
        assert row["source"] == "box_scores" and row["injury_status"] == "OUT"
        assert row["first_injury_status"] == "ACTIVE"


def test_merge_pool_wins_a_same_time_tie_in_any_order():
    a, b = capture(at(17, 14), "OUT", "box_scores"), capture(at(17, 14), "ACTIVE")
    for order in ([a, b], [b, a]):
        (row,) = inj.merge_rows(order)
        assert row["source"] == "player_pool" and row["injury_status"] == "ACTIVE"


def test_merge_full_tie_goes_to_the_later_row_and_inputs_are_not_mutated():
    a, b = capture(at(17, 14), "OUT"), capture(at(17, 14), "ACTIVE")
    (row,) = inj.merge_rows([a, b])
    assert row["injury_status"] == "ACTIVE"
    assert a["injury_status"] == "OUT" and b["first_injury_status"] == "ACTIVE"


def test_merge_empty():
    assert inj.merge_rows([]) == []


# ---- the upsert statement mirrors merge_rows ----

def test_upsert_sql_updates_every_non_key_column_once():
    sql = inj.upsert_sql()
    set_clause = sql.split("DO UPDATE SET", 1)[1]
    assigned = [line.strip().split(" = ")[0] for line in set_clause.strip().split(",\n")]
    assert sorted(assigned) == sorted(inj.LATEST_COLS + inj.FIRST_COLS)
    assert "ON CONFLICT (snapshot_date, espn_player_id)" in sql
    assert len(inj.COLS) == len(set(inj.COLS))
    for c in inj.LATEST_COLS:
        assert (f"{c} = CASE WHEN (EXCLUDED.source = 'player_pool', EXCLUDED.captured_at) "
                f">= (t.source = 'player_pool', t.captured_at) THEN EXCLUDED.{c} ELSE t.{c} END") in sql
    # the SQL ranks sources as a boolean (player_pool or not); rank() must agree
    assert {s for s, r in inj.SOURCE_RANK.items() if r == max(inj.SOURCE_RANK.values())} == {"player_pool"}
    assert "least(t.first_captured_at, EXCLUDED.first_captured_at)" in sql


def test_ddl_has_every_column():
    ddl = (inj.config.SQL_BUILD_DIR / "01_raw.sql").read_text(encoding="utf-8")
    block = ddl.split("CREATE TABLE IF NOT EXISTS raw.espn_injury_daily", 1)[1].split("\n);", 1)[0]
    declared = [line.split()[0] for line in block.strip("( \n").splitlines()
                if line.strip() and not line.strip().startswith(("PRIMARY", "--"))]
    assert declared == inj.COLS
    assert "PRIMARY KEY (snapshot_date, espn_player_id)" in block


def test_validate_has_injury_checks():
    checks = [c for c in validate.CHECKS if c.table == "raw.espn_injury_daily"]
    assert len(checks) >= 3
    assert any("one row per" in c.name and c.severity == "error" for c in checks)
    assert any("latest player-pool load" in c.name and c.severity == "error" for c in checks)
