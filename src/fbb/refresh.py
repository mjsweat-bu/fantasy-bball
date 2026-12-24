"""Refresh the league: load new ESPN data, then rebuild the core tables.

    python -m fbb.refresh                  -> load + rebuild the current season (ESPN + NBA game logs)
    python -m fbb.refresh --season 2026    -> a different season
    python -m fbb.refresh --history        -> load every season the league has existed
    python -m fbb.refresh --skip-load      -> rebuild only (no API calls)

A load of the current season also saves today's ESPN injury tags to
raw.espn_injury_daily (from the player pool it fetches anyway); --skip-load doesn't.
To save only the tags: python -m fbb.ingest_injuries (2 ESPN requests).
If stats.nba.com doesn't answer (it refuses some cloud servers), the refresh warns and goes on: ESPN's
box scores (fbb.ingest_espn_box, raw.espn_box_scores) then fill core.player_games for every played
game of the current season stats.nba.com hasn't delivered, until it does (past seasons stay stats.nba.com
only: the models' history). That loader also only warns on failure.
It also loads betting lines (fbb.ingest_odds, raw.espn_game_odds) for games from
yesterday to tomorrow after the NBA game logs; a failure there only warns. Backfill with
python -m fbb.ingest_odds --backfill (~1,230 ESPN requests per season).

Run from anywhere. Connects through fbb.db: DATABASE_URL (Neon) if set, otherwise the
local Docker database. No psql or Docker CLI needed.
Each build script runs in a transaction, so a failure leaves that table as it was.
After the build, a current-season refresh serves the champion projection model (python -m fbb.ml.score:
ml.player_projections; --skip-score skips it, and a failure there only warns), then logs each finished
fantasy week's live comparison to MLflow once (fbb.ml.score --weekly; same skip, also only warns) and scores the
day's breakout alerts (python -m fbb.ml.breakout: ml.breakout_alerts; same skip, also only warns).
Then the data checks in
fbb.validate run; a failed check exits with code 1.
"""
import argparse, sys, time

from fbb import config
from fbb import ingest, ingest_espn_box, ingest_nba, ingest_odds, validate

from fbb.db import get_conn


def build():
    # numeric order = build order (raw -> core)
    scripts = sorted(config.SQL_BUILD_DIR.glob("[0-9][0-9]_*.sql"))
    conn = get_conn()
    try:
        for path in scripts:
            start = time.time()
            try:
                with conn:                      # one transaction per script (commit / rollback)
                    with conn.cursor() as cur:
                        cur.execute(path.read_text(encoding="utf-8"))
            except Exception as e:
                print(f"--- FAIL  {path.name}")
                print(str(e).strip())
                sys.exit(1)
            print(f"--- built {path.name} ({time.time() - start:.0f}s)")
    finally:
        conn.close()


def load_nba(season, fallback):
    """fbb.ingest_nba for a season. When stats.nba.com doesn't answer and the ESPN fallback runs after it
    (fallback=True: the current season, not --history), only warns; any other error, or no fallback, fails."""
    try:
        ingest_nba.main([str(season)])
    except ingest_nba.Unavailable as e:
        if not fallback:
            raise
        print(f"--- WARN  NBA game logs not loaded: {type(e).__name__}: {str(e).strip()[:300]}")


def load_espn_box(season):
    """fbb.ingest_espn_box: ESPN box scores for played games stats.nba.com hasn't delivered. Never fails the
    refresh: fbb.validate flags the schedule gaps it leaves."""
    try:
        ingest_espn_box.main(["--season", str(season)])
    except Exception as e:                      # noqa: BLE001 (ESPN down, throttled, ...)
        print(f"--- WARN  ESPN box scores not loaded: {type(e).__name__}: {str(e).strip()[:300]}")


def load_odds():
    """fbb.ingest_odds for the current season. Never fails the refresh: core.game_odds just keeps
    yesterday's lines, and the next run fetches what this one missed."""
    try:
        ingest_odds.main([])
    except Exception as e:                      # noqa: BLE001 (ESPN down, throttled, ...)
        print(f"--- WARN  odds not loaded: {type(e).__name__}: {str(e).strip()[:300]}")


def serve_projections():
    """fbb.ml.score as of today. Never fails the refresh: the lineup tools fall back to their blend, and
    fbb.validate warns when the table is stale."""
    try:
        from fbb.ml import score
        score.main([])
    except Exception as e:                      # noqa: BLE001 (no MLflow store, no model, ...)
        print(f"--- WARN  projections not served: {type(e).__name__}: {str(e).strip()[:300]}")


def weekly_compare():
    """Each finished fantasy week's served projections vs actuals, logged to MLflow once (fbb.ml.score --weekly).
    Never fails the refresh."""
    try:
        from fbb.ml import score
        print(f"--- live compare: {score.weekly_compare()}")
    except Exception as e:                      # noqa: BLE001 (no MLflow store, no table yet, ...)
        print(f"--- WARN  weekly compare skipped: {type(e).__name__}: {str(e).strip()[:300]}")


def serve_breakouts():
    """fbb.ml.breakout as of today. Never fails the refresh: the dashboard keeps showing the last list, with its date."""
    try:
        from fbb.ml import breakout
        breakout.score()
    except Exception as e:                      # noqa: BLE001 (no value cache for last season, ...)
        print(f"--- WARN  breakout alerts not scored: {type(e).__name__}: {str(e).strip()[:300]}")


def summary():
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT s.season, s.league_name, s.scoring_type, s.num_teams,
                       (SELECT count(*) FROM core.matchups m WHERE m.season = s.season) AS matchups,
                       (SELECT count(*) FROM core.player_days d WHERE d.season = s.season) AS player_days,
                       (SELECT count(*) FROM core.transactions t WHERE t.season = s.season) AS transactions
                FROM core.seasons s ORDER BY s.season""")
            print("|".join(d[0] for d in cur.description))
            for row in cur.fetchall():
                print("|".join(str(v) for v in row))
    finally:
        conn.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Load ESPN league data and rebuild the tables.")
    p.add_argument("--season", type=int, default=config.current_season())
    p.add_argument("--history", action="store_true", help="load every season of the league")
    p.add_argument("--full", action="store_true", help="refetch every day, not just new/recent")
    p.add_argument("--skip-load", action="store_true", help="rebuild only, no API calls")
    p.add_argument("--skip-score", action="store_true", help="don't serve projections or breakout alerts (fbb.ml.score, fbb.ml.breakout)")
    a = p.parse_args()

    if not a.skip_load:
        argv = ["history"] if a.history else [str(a.season)]
        ingest.main(argv + (["--full"] if a.full else []))
        live = not a.history and a.season == config.current_season()
        load_nba(a.season, fallback=live)  # NBA game logs; backfill with python -m fbb.ingest_nba 2022 2027
        if live:
            load_espn_box(a.season)        # ESPN box scores for games stats.nba.com hasn't delivered
            load_odds()                    # betting lines; backfill with python -m fbb.ingest_odds --backfill
    build()
    if not a.skip_score and not a.history and a.season == config.current_season():
        serve_projections()
        weekly_compare()
        serve_breakouts()
    summary()
    if not validate.run():
        sys.exit(1)
