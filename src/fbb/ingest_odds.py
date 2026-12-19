"""Load betting lines for NBA games (from ESPN) into raw.espn_game_odds: DraftKings, ESPN BET for 2024-25.

    python -m fbb.ingest_odds                       -> current season: games from yesterday to
                                                       tomorrow (Eastern), plus any played game
                                                       that has no row yet
    python -m fbb.ingest_odds --backfill            -> every season since 2022
    python -m fbb.ingest_odds --backfill 2024 2025  -> those seasons

One request per game to ESPN's core API (no login):
    sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{id}/competitions/{id}/odds
It returns one item per sportsbook. One book per season is kept, by exact name (BOOKS):
'DraftKings', except 2025 (2024-25), when ESPN carried only 'ESPN BET'. In-game items
('... - Live Odds') and other books are ignored; there's no fallback within a season.
A game with no item from its book still gets a row (payload null), so the backfill is
resumable and doesn't ask for it again. Lines appear about a day before tip, so games
from yesterday to tomorrow are always re-fetched: that locks in the closing line.
A re-fetch that finds no line never erases one already stored.

The games come from raw.espn_pro_schedule (the same ids as core.team_schedule.espn_game_id),
so this runs after fbb.ingest has loaded the schedule. Only games up to tomorrow are
fetched; later ones have no line yet. A season backfill is ~1,230 requests.
"""
import argparse, datetime as dt, re, sys, time
from zoneinfo import ZoneInfo

import requests
from psycopg2.extras import execute_values, Json

from fbb import config
from fbb.db import get_conn
from fbb.ingest import ensure_schema

URL = ("https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba"
       "/events/{id}/competitions/{id}/odds")
BOOK = "DraftKings"
BOOKS = {2025: "ESPN BET"}      # season -> book where it isn't DraftKings (ESPN had no DraftKings in 2024-25)
FIRST_SEASON = 2022             # core.team_schedule starts here
PAUSE = 0.25                    # seconds between requests
TIMEOUT = 20                    # seconds per request
RETRIES = 5
COMMIT_EVERY = 25
EASTERN = ZoneInfo("America/New_York")

DROP_KEYS = {"$ref", "links", "logos", "propBets"}
PRICE_FORMATS = {"value", "displayValue", "alternateDisplayValue", "decimal", "fraction"}


# --- parsing (pure functions, tested offline) ---------------------------------------

def book_for(season):
    """The sportsbook stored for a season."""
    return BOOKS.get(season, BOOK)


def pick_line(response, season):
    """The provider item named exactly as the season's book from an /odds response, or None."""
    book = book_for(season)
    for item in (response or {}).get("items") or []:
        if (item.get("provider") or {}).get("name") == book:
            return item
    return None


def slim(obj):
    """The item without links and duplicate formats: drops $ref / links / logos / propBets,
    keeps only 'american' in price objects (which also carry value, decimal, fraction...),
    and turns a team {"$ref": ".../teams/6?..."} into {"id": "6"}."""
    if isinstance(obj, list):
        return [slim(v) for v in obj]
    if not isinstance(obj, dict):
        return obj
    if "american" in obj:
        obj = {k: v for k, v in obj.items() if k not in PRICE_FORMATS}
    out = {k: slim(v) for k, v in obj.items() if k not in DROP_KEYS}
    team = obj.get("team")
    if isinstance(team, dict) and "$ref" in team:
        m = re.search(r"/teams/(\d+)", team["$ref"])
        out["team"] = {"id": m.group(1)} if m else {}
    return out


def american(text):
    """An 'american' string as a number: '-4.5' -> -4.5, '+160' -> 160, 'EVEN' -> 100,
    'PK' -> 0. None for anything else (missing, 'OFF')."""
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return float(text)
    s = str(text).strip().upper()
    if s in ("EVEN", "EV"):
        return 100.0
    if s in ("PK", "PICK"):
        return 0.0
    return float(s) if re.fullmatch(r"[+-]?\d+(\.\d+)?", s) else None


def _first(*values):
    return next((v for v in values if v is not None), None)


def _price(side, phase, market):
    return american(((side.get(phase) or {}).get(market) or {}).get("american"))


def lines(payload):
    """Spread, moneyline and total from a slimmed book item, as core.game_odds builds
    them: close where present, else current; open only where ESPN kept it.
    Spreads are from each team's side (negative = favorite). The item's top-level `spread`
    is the home team's line; it fills in when a team side has no pointSpread."""
    home, away = payload.get("homeTeamOdds") or {}, payload.get("awayTeamOdds") or {}
    top = american(payload.get("spread"))
    out = {
        "total_close": _first(american(((payload.get("close") or {}).get("total") or {}).get("american")),
                              american(((payload.get("current") or {}).get("total") or {}).get("american")),
                              american(payload.get("overUnder"))),
        "total_open": american(((payload.get("open") or {}).get("total") or {}).get("american")),
    }
    for name, side, fallback in (("home", home, top), ("away", away, None if top is None else -top)):
        out[f"{name}_spread_close"] = _first(_price(side, "close", "pointSpread"),
                                             _price(side, "current", "pointSpread"), fallback)
        out[f"{name}_spread_open"] = _price(side, "open", "pointSpread")
        out[f"{name}_ml_close"] = _first(_price(side, "close", "moneyLine"),
                                         _price(side, "current", "moneyLine"), american(side.get("moneyLine")))
        out[f"{name}_ml_open"] = _price(side, "open", "moneyLine")
    return out


def implied_prob(ml):
    """Break-even probability of an American moneyline (vig included)."""
    return -ml / (-ml + 100) if ml < 0 else 100 / (ml + 100)


def vig_free_prob(ml, opp_ml):
    """Win probability from both sides' moneylines with the vig removed (normalized)."""
    if ml is None or opp_ml is None:
        return None
    p, q = implied_prob(ml), implied_prob(opp_ml)
    return p / (p + q)


def implied_points(total, spread):
    """A team's implied points: total/2 - spread/2 (spread from its own side)."""
    if total is None or spread is None:
        return None
    return total / 2 - spread / 2


# --- loading -------------------------------------------------------------------------

def fetch(session, game_id, season):
    """The season's book's item for a game (slimmed), or None if ESPN has no line from that book."""
    for attempt in range(RETRIES):
        try:
            r = session.get(URL.format(id=game_id), params={"lang": "en", "region": "us"}, timeout=TIMEOUT)
            if r.status_code == 404:
                return None
            if r.status_code in (401, 403):
                raise RuntimeError(f"ESPN answered {r.status_code} for game {game_id}; stopping")
            r.raise_for_status()
            item = pick_line(r.json(), season)
            return slim(item) if item else None
        except (requests.RequestException, ValueError) as e:
            wait = 5 * 2 ** attempt
            print(f"    game {game_id}: {type(e).__name__}, retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"ESPN kept failing for game {game_id}")


GAMES_SQL = """
    WITH games AS (
        SELECT DISTINCT ON ((g ->> 'id')::bigint)
            s.season,
            (g ->> 'id')::bigint AS espn_game_id,
            (to_timestamp((g ->> 'date')::bigint / 1000.0) AT TIME ZONE 'America/New_York')::date AS game_date
        FROM raw.espn_pro_schedule s
        CROSS JOIN LATERAL jsonb_array_elements(s.payload #> '{settings,proTeams}') t
        CROSS JOIN LATERAL jsonb_each(t -> 'proGamesByScoringPeriod') sp
        CROSS JOIN LATERAL jsonb_array_elements(sp.value) g
        WHERE (t ->> 'id')::int <> 0 AND s.season = ANY(%(seasons)s)
        ORDER BY (g ->> 'id')::bigint
    )
    SELECT g.season, g.espn_game_id, g.game_date
    FROM games g
    LEFT JOIN raw.espn_game_odds o USING (espn_game_id)
    WHERE g.game_date BETWEEN %(today)s::date - 1 AND %(today)s::date + 1      -- always re-fetch
       OR (g.game_date < %(today)s::date - 1 AND o.espn_game_id IS NULL)     -- never fetched
    ORDER BY g.game_date, g.espn_game_id
"""

UPSERT_SQL = """
    INSERT INTO raw.espn_game_odds (espn_game_id, season, payload) VALUES %s
    ON CONFLICT (espn_game_id) DO UPDATE
    SET season = EXCLUDED.season,
        payload = coalesce(EXCLUDED.payload, raw.espn_game_odds.payload),   -- never erase a line
        -- a re-fetch that finds no line keeps the old fetch time too, so line_fetched_at stays the line's own
        fetched_at = CASE WHEN EXCLUDED.payload IS NOT NULL THEN now() ELSE raw.espn_game_odds.fetched_at END
"""


def load(conn, seasons, today=None):
    today = today or dt.datetime.now(EASTERN).date()
    with conn.cursor() as cur:
        cur.execute(GAMES_SQL, {"seasons": list(seasons), "today": today})
        games = cur.fetchall()
    print(f"--- odds: {len(games)} games to fetch (seasons {min(seasons)}-{max(seasons)})")
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0 (fbb data loader)"
    batch, found = [], 0
    start = time.time()
    for i, (season, game_id, game_date) in enumerate(games, 1):
        payload = fetch(session, game_id, season)
        found += payload is not None
        batch.append((game_id, season, Json(payload) if payload is not None else None))
        if len(batch) >= COMMIT_EVERY or i == len(games):
            with conn.cursor() as cur:
                execute_values(cur, UPSERT_SQL, batch)
            conn.commit()
            batch = []
            print(f"    {i}/{len(games)} through {game_date}: {found} with a line "
                  f"({time.time() - start:.0f}s)", flush=True)
        time.sleep(PAUSE)
    return len(games), found


def main(argv=None):
    p = argparse.ArgumentParser(description="Load NBA betting lines (DraftKings; ESPN BET for 2024-25) from ESPN.")
    p.add_argument("--backfill", nargs="*", type=int, metavar="SEASON",
                   help="every game without a row: all seasons since 2022, or the given ones (first last)")
    a = p.parse_args(argv)
    current = config.current_season()
    if a.backfill is None:
        seasons = [current]
    elif len(a.backfill) == 0:
        seasons = list(range(FIRST_SEASON, current + 1))
    elif len(a.backfill) == 1:
        seasons = a.backfill
    else:
        seasons = list(range(a.backfill[0], a.backfill[1] + 1))
    conn = get_conn()
    try:
        ensure_schema(conn)
        n, found = load(conn, seasons)
        print(f"--- odds: {n} games fetched, {found} with a line")
    finally:
        conn.close()


if __name__ == "__main__":
    main(sys.argv[1:])
