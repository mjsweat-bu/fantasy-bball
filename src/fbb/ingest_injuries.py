"""Daily snapshot of ESPN injury tags -> raw.espn_injury_daily (append-only history).

ESPN only ever returns a player's *current* injury tag, so yesterday's tags are lost
unless they're saved. Every `python -m fbb.refresh` / `python -m fbb.ingest` of the
current season writes one row per player in ESPN's player pool (rostered and free
agents) from the pool it already fetched, at no extra request.

    python -m fbb.ingest_injuries               -> snapshot now (2 ESPN requests, nothing else)
    python -m fbb.ingest_injuries --backfill    -> rebuild past snapshots from raw.* (no API calls)

Grain: one row per (snapshot_date, espn_player_id), snapshot_date = the US Eastern date of
the capture. Several captures on one day merge into one row. The best capture fills the
row (captured_at and every status column): a player_pool capture outranks a box_scores
one whatever their times (the pool has ownership and news fields; box-score player
objects don't), then the latest wins. first_captured_at / first_injury_status keep the
earliest capture of any source, so a late-evening load can't hide the tag that stood
before tip-off.

--backfill reads the player objects already stored in raw.espn_players and
raw.espn_scoring_periods. Their tags are as of each row's fetched_at (ESPN returns the
current tag even for past days), so each stored load is one snapshot. Loads of a past
season made after it ended describe a later date, not that season, and are skipped.
"""
import sys
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from fbb import config

LEAGUE_TZ = ZoneInfo("America/New_York")   # ESPN's fantasy days and NBA game dates are Eastern

KEY = ["snapshot_date", "espn_player_id"]
LATEST_COLS = ["season", "captured_at", "player_name", "pro_team_id", "pro_team", "injury_status",
               "injured", "active", "roster_status", "on_team_id", "percent_owned", "percent_started",
               "last_news_at", "source"]
FIRST_COLS = ["first_captured_at", "first_injury_status"]
COLS = KEY + LATEST_COLS + FIRST_COLS

# kona_player_info for the whole pool, most-owned first (same request fbb.ingest makes)
POOL_FILTER = {"players": {"limit": 3000, "sortPercOwned": {"sortPriority": 1, "sortAsc": False}}}


def snapshot_date(captured_at):
    """The league's local (US Eastern) date of a capture time. Needs a tz-aware datetime."""
    if captured_at.tzinfo is None:
        raise ValueError("captured_at must be timezone-aware")
    return captured_at.astimezone(LEAGUE_TZ).date()


def in_season(season, captured_at):
    """True when a capture on that date describes `season` (the season under way then)."""
    return config.current_season(snapshot_date(captured_at)) == season


def _epoch_ms(v):
    return datetime.fromtimestamp(v / 1000, tz=timezone.utc) if v else None


def entry_row(entry, season, captured_at, source, pro_teams=None):
    """One player pool entry ({id, onTeamId, status, player: {...}}) -> a row dict, or None
    when it has no player id. Works for kona_player_info entries and for the
    playerPoolEntry of a box-score roster entry (which lacks ownership and news date)."""
    player = entry.get("player") or {}
    pid = entry.get("id")
    if pid is None:                       # missing, or null from the backfill's jsonb_build_object
        pid = player.get("id")
    if pid is None:
        return None
    own = player.get("ownership") or {}
    team_id = player.get("proTeamId")
    status = player.get("injuryStatus")
    return {
        "snapshot_date": snapshot_date(captured_at),
        "espn_player_id": int(pid),
        "season": season,
        "captured_at": captured_at,
        "player_name": player.get("fullName"),
        "pro_team_id": team_id,
        "pro_team": (pro_teams or {}).get(team_id),
        "injury_status": status,
        "injured": player.get("injured"),
        "active": player.get("active"),
        "roster_status": entry.get("status"),
        "on_team_id": entry.get("onTeamId"),
        "percent_owned": own.get("percentOwned"),
        "percent_started": own.get("percentStarted"),
        "last_news_at": _epoch_ms(player.get("lastNewsDate")),
        "source": source,
        "first_captured_at": captured_at,
        "first_injury_status": status,
    }


def parse_entries(entries, season, captured_at, source, pro_teams=None):
    rows = (entry_row(e, season, captured_at, source, pro_teams) for e in entries)
    return [r for r in rows if r is not None]


SOURCE_RANK = {"box_scores": 0, "player_pool": 1}   # higher fills the row; see upsert_sql


def rank(row):
    """Which capture fills a day's row: the richer source first, then the latest."""
    return (SOURCE_RANK.get(row["source"], 0), row["captured_at"])


def merge_rows(rows):
    """Collapse rows to one per (snapshot_date, espn_player_id), the same way the upsert
    does: the highest rank() fills the row (pool before box scores, then latest; a full tie
    goes to the later row), the earliest first_captured_at keeps its status. Needed before
    a bulk upsert, which can't touch one key twice in a statement."""
    out = {}
    for r in rows:
        k = (r["snapshot_date"], r["espn_player_id"])
        have = out.get(k)
        if have is None:
            out[k] = dict(r)
            continue
        if r["first_captured_at"] < have["first_captured_at"]:
            first = (r["first_captured_at"], r["first_injury_status"])
        else:
            first = (have["first_captured_at"], have["first_injury_status"])
        merged = dict(r) if rank(r) >= rank(have) else have
        merged["first_captured_at"], merged["first_injury_status"] = first
        out[k] = merged
    return list(out.values())


def upsert_sql():
    """INSERT ... ON CONFLICT with merge_rows' rule, so loads in any order (and reruns of
    --backfill) end with the same table."""
    newer = ("(EXCLUDED.source = 'player_pool', EXCLUDED.captured_at) "
             ">= (t.source = 'player_pool', t.captured_at)")   # = rank(): false < true
    latest = [f"{c} = CASE WHEN {newer} THEN EXCLUDED.{c} ELSE t.{c} END" for c in LATEST_COLS]
    first = [
        "first_injury_status = CASE WHEN EXCLUDED.first_captured_at < t.first_captured_at "
        "THEN EXCLUDED.first_injury_status ELSE t.first_injury_status END",
        "first_captured_at = least(t.first_captured_at, EXCLUDED.first_captured_at)",
    ]
    return (f"INSERT INTO raw.espn_injury_daily AS t ({', '.join(COLS)}) VALUES %s\n"
            f"ON CONFLICT ({', '.join(KEY)}) DO UPDATE SET\n    " + ",\n    ".join(latest + first))


def upsert(cur, rows):
    """Write rows (any number of captures) to raw.espn_injury_daily. Returns rows written."""
    from psycopg2.extras import execute_values
    rows = merge_rows(rows)
    if rows:
        execute_values(cur, upsert_sql(), [tuple(r[c] for c in COLS) for r in rows], page_size=1000)
    return len(rows)


def pro_team_map():
    from espn_api.basketball import constant as C
    return dict(C.PRO_TEAM_MAP)


def save_pool(cur, season, players, captured_at):
    """Called by fbb.ingest with the player pool it just stored in raw.espn_players. Writes
    the snapshot only for the season under way at captured_at; returns the row count or None."""
    if not in_season(season, captured_at):
        return None
    return upsert(cur, parse_entries(players, season, captured_at, "player_pool", pro_team_map()))


def status_counts(cur, day):
    cur.execute("""SELECT coalesce(injury_status, '(none)'), count(*) FROM raw.espn_injury_daily
                   WHERE snapshot_date = %s GROUP BY 1 ORDER BY 2 DESC""", (day,))
    return ", ".join(f"{s} {n}" for s, n in cur.fetchall())


def snapshot_now(conn, season=None):
    """Fetch the current player pool from ESPN and save today's snapshot (2 requests)."""
    from fbb import ingest
    season = season or config.current_season()
    req = ingest.client(season)
    period = req.league_get(params={"view": "mStatus"})["scoringPeriodId"]
    players = req.league_get(params={"view": "kona_player_info", "scoringPeriodId": period},
                             headers=ingest.filter_header(POOL_FILTER)).get("players", [])
    captured_at = datetime.now(timezone.utc)   # when ESPN answered: never earlier than the tags
    with conn, conn.cursor() as cur:
        n = save_pool(cur, season, players, captured_at)
    if n is None:
        print(f"--- {season} is not the season under way; no injury snapshot written")
        return
    with conn.cursor() as cur:
        print(f"--- injury snapshot {snapshot_date(captured_at)} ({season}): {n} players "
              f"({status_counts(cur, snapshot_date(captured_at))})")


# slim player objects: the stat splits and ratings are most of the payload and not needed here
BACKFILL_SOURCES = {
    "player_pool": """
        SELECT season, fetched_at,
               jsonb_build_object('id', payload->'id', 'onTeamId', payload->'onTeamId',
                                  'status', payload->'status', 'player', (payload->'player') - 'stats')
        FROM raw.espn_players WHERE season = %s""",
    "box_scores": """
        SELECT sp.season, sp.fetched_at,
               jsonb_build_object('id', pe->'id', 'onTeamId', pe->'onTeamId',
                                  'status', pe->'status', 'player', (pe->'player') - 'stats')
        FROM raw.espn_scoring_periods sp
        CROSS JOIN jsonb_array_elements(sp.payload->'schedule') m
        CROSS JOIN LATERAL (
            SELECT jsonb_array_elements(m #> '{home,rosterForCurrentScoringPeriod,entries}')
            UNION ALL
            SELECT jsonb_array_elements(m #> '{away,rosterForCurrentScoringPeriod,entries}')) x(e)
        CROSS JOIN LATERAL (SELECT x.e->'playerPoolEntry') y(pe)
        WHERE sp.season = %s AND pe IS NOT NULL""",
}


def backfill(conn, season=None):
    """Snapshots from the player objects already stored in raw.*: one per stored load."""
    season = season or config.current_season()
    teams = pro_team_map()
    rows, skipped = [], 0
    with conn.cursor() as cur:
        for source, sql in BACKFILL_SOURCES.items():
            cur.execute(sql, (season,))
            for row_season, fetched_at, entry in cur.fetchall():
                if not in_season(row_season, fetched_at):
                    skipped += 1
                    continue
                r = entry_row(entry, row_season, fetched_at, source, teams)
                if r:
                    rows.append(r)
    with conn, conn.cursor() as cur:
        n = upsert(cur, rows)
        print(f"--- backfill {season}: {len(rows)} player objects -> {n} snapshot rows "
              f"({skipped} skipped: loaded after the season)")
        cur.execute("""SELECT snapshot_date, count(*), string_agg(DISTINCT source, ',')
                       FROM raw.espn_injury_daily WHERE season = %s GROUP BY 1 ORDER BY 1""", (season,))
        for day, count, sources in cur.fetchall():
            print(f"    {day}: {count} players ({sources})")


def main(argv):
    from fbb import ingest
    from fbb.db import get_conn
    seasons = [int(a) for a in argv if not a.startswith("--")]
    season = seasons[0] if seasons else None
    conn = get_conn()
    try:
        ingest.ensure_schema(conn)    # creates raw.espn_injury_daily on first run
        if "--backfill" in argv:
            backfill(conn, season)
        else:
            snapshot_now(conn, season)
    finally:
        conn.close()


if __name__ == "__main__":
    main(sys.argv[1:])
