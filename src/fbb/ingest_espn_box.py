"""Load ESPN NBA box scores into raw.espn_box_scores: the fallback for games stats.nba.com hasn't delivered.

    python -m fbb.ingest_espn_box                     -> current season: every played game with no
                                                         stats.nba.com logs yet (raw.nba_game_logs)
    python -m fbb.ingest_espn_box --since 2026-12-07  -> also every game from that date on, logs or not
                                                         (to compare the two sources; see fbb.validate)

stats.nba.com stays the primary source: core.player_games takes a game from ESPN only while
raw.nba_game_logs has no rows for it (matched by date and home team), and maps ESPN athletes to
NBA player ids through ref.player_xwalk. It exists because stats.nba.com refuses GitHub's
runners (dashboard-site.yml), while ESPN answers them.

One request per game to ESPN's site API (no login):
    site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={id}
The response is ~0.5 MB (play-by-play, news, odds...); slim() keeps the game header and the box
score (~20 KB). Only finished games (status completed) are stored; one that isn't final yet
(still playing, postponed) is asked for again on the next run. Games from the last two days are
re-fetched while stats.nba.com still lacks them, to pick up ESPN's stat corrections.

The games come from raw.espn_pro_schedule (the same ids as core.team_schedule.espn_game_id),
so this runs after fbb.ingest has loaded the schedule.
"""
import argparse, datetime as dt, sys, time
from zoneinfo import ZoneInfo

import requests
from psycopg2.extras import execute_values, Json

from fbb import config
from fbb.db import get_conn
from fbb.ingest import ensure_schema

URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary"
PAUSE = 0.25                    # seconds between requests
TIMEOUT = 20                    # seconds per request
RETRIES = 5
COMMIT_EVERY = 25
REFETCH_DAYS = 2                # re-fetch fallback games this recent (stat corrections)
EASTERN = ZoneInfo("America/New_York")


# --- parsing (pure functions, tested offline) ---------------------------------------

def _team(t):
    return {"id": str((t or {}).get("id")), "abbreviation": (t or {}).get("abbreviation")}


def slim(summary):
    """The parts of a /summary response core.player_games needs, keeping ESPN's field names:
        {id, date, season: {year, type}, status: {name, completed},
         competitors: [{homeAway, winner, score, team: {id, abbreviation}}],
         players: [{team: {id, abbreviation},
                    athletes: [{athlete: {id, displayName}, starter, didNotPlay, reason, ejected,
                                stats: {"MIN": "38", "PTS": "19", "FG": "7-13", "3PT": "2-5", ...}}]}]}
    Each athlete's `stats` array is zipped with its block's `names` into an object, so the build
    reads stats by name, not position. A player who didn't play has stats {}."""
    header = summary.get("header") or {}
    comp = (header.get("competitions") or [{}])[0]
    status = (comp.get("status") or {}).get("type") or {}
    players = []
    for side in (summary.get("boxscore") or {}).get("players") or []:
        athletes = []
        for block in side.get("statistics") or []:
            names = block.get("names") or []
            for a in block.get("athletes") or []:
                ath = a.get("athlete") or {}
                stats = a.get("stats") or []
                athletes.append({
                    "athlete": {"id": str(ath.get("id")), "displayName": ath.get("displayName")},
                    "starter": a.get("starter"), "didNotPlay": a.get("didNotPlay"),
                    "reason": a.get("reason"), "ejected": a.get("ejected"),
                    "stats": dict(zip(names, stats)) if len(stats) == len(names) else {},
                })
        players.append({"team": _team(side.get("team")), "athletes": athletes})
    return {
        "id": str(header.get("id") or comp.get("id")),
        "date": comp.get("date"),
        "season": {"year": (header.get("season") or {}).get("year"),
                   "type": (header.get("season") or {}).get("type")},
        "status": {"name": status.get("name"), "completed": bool(status.get("completed"))},
        "competitors": [{"homeAway": c.get("homeAway"), "winner": c.get("winner"), "score": c.get("score"),
                         "team": _team(c.get("team"))} for c in comp.get("competitors") or []],
        "players": players,
    }


def is_final(game):
    """True when a slimmed game is over and has a box score for both teams."""
    return bool(game["status"]["completed"]) and len(game["players"]) == 2 and all(
        any(a["stats"] for a in side["athletes"]) for side in game["players"])


def made_attempted(text):
    """'7-13' -> (7, 13)."""
    made, att = str(text).split("-")
    return int(made), int(att)


def player_rows(game):
    """One dict per athlete who played, in core.player_games' stat columns (for tests and checks;
    the build does the same in SQL). `minutes` is ESPN's whole minutes, as stats.nba.com reports them."""
    rows = []
    for side in game["players"]:
        for a in side["athletes"]:
            s = a["stats"]
            if a["didNotPlay"] or not s:
                continue
            fgm, fga = made_attempted(s["FG"])
            fg3m, fg3a = made_attempted(s["3PT"])
            ftm, fta = made_attempted(s["FT"])
            rows.append({
                "espn_player_id": int(a["athlete"]["id"]), "team_id": int(side["team"]["id"]),
                "minutes": int(s["MIN"]), "pts": int(s["PTS"]), "reb": int(s["REB"]),
                "oreb": int(s["OREB"]), "dreb": int(s["DREB"]), "ast": int(s["AST"]),
                "stl": int(s["STL"]), "blk": int(s["BLK"]), "tov": int(s["TO"]),
                "fgm": fgm, "fga": fga, "fg3m": fg3m, "fg3a": fg3a, "ftm": ftm, "fta": fta,
                "pf": int(s["PF"]), "plus_minus": int(str(s["+/-"]).replace("+", "")),
            })
    return rows


# --- loading -------------------------------------------------------------------------

def fetch(session, game_id):
    """The slimmed summary of a game, or None if ESPN doesn't know it."""
    for attempt in range(RETRIES):
        try:
            r = session.get(URL, params={"event": game_id}, timeout=TIMEOUT)
            if r.status_code == 404:
                return None
            if r.status_code in (401, 403):
                raise RuntimeError(f"ESPN answered {r.status_code} for game {game_id}; stopping")
            r.raise_for_status()
            return slim(r.json())
        except (requests.RequestException, ValueError) as e:
            wait = 5 * 2 ** attempt
            print(f"    game {game_id}: {type(e).__name__}, retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"ESPN kept failing for game {game_id}")


# Played games of the season (Eastern date up to today) that stats.nba.com hasn't delivered (no log row
# for the home team on that date), unless already stored and older than the re-fetch window; with
# `since`, every game from that date on as well.
GAMES_SQL = """
    WITH games AS (
        SELECT DISTINCT ON ((g ->> 'id')::bigint)
            s.season,
            (g ->> 'id')::bigint AS espn_game_id,
            (g ->> 'homeProTeamId')::int AS home_team_id,
            (to_timestamp((g ->> 'date')::bigint / 1000.0) AT TIME ZONE 'America/New_York')::date AS game_date
        FROM raw.espn_pro_schedule s
        CROSS JOIN LATERAL jsonb_array_elements(s.payload #> '{settings,proTeams}') t
        CROSS JOIN LATERAL jsonb_each(t -> 'proGamesByScoringPeriod') sp
        CROSS JOIN LATERAL jsonb_array_elements(sp.value) g
        WHERE (t ->> 'id')::int <> 0 AND s.season = %(season)s
        ORDER BY (g ->> 'id')::bigint
    ),
    logged AS (
        SELECT DISTINCT (payload ->> 'GAME_DATE')::date AS game_date, payload ->> 'TEAM_ABBREVIATION' AS team
        FROM raw.nba_game_logs WHERE season = %(season)s
    )
    SELECT g.season, g.espn_game_id, g.game_date
    FROM games g
    JOIN ref.pro_teams pt ON pt.pro_team_id = g.home_team_id
    LEFT JOIN raw.espn_box_scores b USING (espn_game_id)
    WHERE g.game_date <= %(today)s
      AND (   (g.game_date >= %(since)s::date)
           OR (NOT EXISTS (SELECT 1 FROM logged l
                           WHERE l.game_date = g.game_date AND l.team = CASE pt.abbrev WHEN 'PHL' THEN 'PHI'
                                                                           WHEN 'PHO' THEN 'PHX' ELSE pt.abbrev END)
               AND (b.espn_game_id IS NULL OR g.game_date >= %(today)s::date - %(refetch)s)))
    ORDER BY g.game_date, g.espn_game_id
"""

UPSERT_SQL = """
    INSERT INTO raw.espn_box_scores (espn_game_id, season, game_date, payload) VALUES %s
    ON CONFLICT (espn_game_id) DO UPDATE
    SET season = EXCLUDED.season, game_date = EXCLUDED.game_date, payload = EXCLUDED.payload, fetched_at = now()
"""


def load(conn, season, since=None, today=None):
    """Fetch and store the season's games that need it. Returns (asked, stored)."""
    today = today or dt.datetime.now(EASTERN).date()
    with conn.cursor() as cur:
        cur.execute(GAMES_SQL, {"season": season, "today": today, "since": since or dt.date.max,
                                "refetch": REFETCH_DAYS})
        games = cur.fetchall()
    print(f"--- espn box scores: {len(games)} games to fetch (season {season})")
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0 (fbb data loader)"
    batch, stored = [], 0
    for i, (season_, game_id, game_date) in enumerate(games, 1):
        game = fetch(session, game_id)
        if game is not None and is_final(game):
            batch.append((game_id, season_, game_date, Json(game)))
            stored += 1
        if batch and (len(batch) >= COMMIT_EVERY or i == len(games)):
            with conn.cursor() as cur:
                execute_values(cur, UPSERT_SQL, batch)
            conn.commit()
            batch = []
            print(f"    {i}/{len(games)} through {game_date}: {stored} final", flush=True)
        time.sleep(PAUSE)
    return len(games), stored


def main(argv=None):
    p = argparse.ArgumentParser(description="Load ESPN NBA box scores for games stats.nba.com hasn't delivered.")
    p.add_argument("--season", type=int, default=config.current_season())
    p.add_argument("--since", type=dt.date.fromisoformat, metavar="YYYY-MM-DD",
                   help="also fetch every game from this date on, even ones stats.nba.com has")
    a = p.parse_args(argv)
    conn = get_conn()
    try:
        ensure_schema(conn)
        n, stored = load(conn, a.season, since=a.since)
        print(f"--- espn box scores: {n} games asked, {stored} final and stored")
    finally:
        conn.close()


if __name__ == "__main__":
    main(sys.argv[1:])
