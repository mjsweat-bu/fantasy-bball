"""Data checks on the built tables.

    python -m fbb.validate                  -> every check
    python -m fbb.validate team_schedule    -> checks for one table (matches on the name)

Each check is a query that returns the rows breaking a rule: zero rows = pass.
"error" checks protect a table's grain or meaning and fail the run (exit code 1);
"warn" checks flag data that is unusual but can be legitimate.
fbb.refresh runs every check after rebuilding the tables.
"""
import sys
from dataclasses import dataclass

from fbb.db import get_conn


@dataclass
class Check:
    table: str
    name: str
    sql: str                 # returns offending rows; zero rows = pass
    severity: str = "error"  # "error" fails the run, "warn" only reports
    requires: str = ""       # a table that may not exist yet: missing (to_regclass) = this check's severity


CHECKS = [
    # ---- core.team_schedule: one row per NBA team per game ----
    Check("core.team_schedule", "every game has exactly two rows (one per team)", """
        SELECT espn_game_id, count(*) AS rows
        FROM core.team_schedule GROUP BY espn_game_id HAVING count(*) <> 2"""),

    Check("core.team_schedule", "every game has one home side and one away side", """
        SELECT espn_game_id, count(*) FILTER (WHERE is_home) AS home_rows
        FROM core.team_schedule GROUP BY espn_game_id
        HAVING count(*) FILTER (WHERE is_home) <> 1"""),

    Check("core.team_schedule", "the two sides of a game agree on teams and date", """
        SELECT a.espn_game_id, a.team, a.opponent, a.game_date
        FROM core.team_schedule a
        WHERE NOT EXISTS (
            SELECT 1 FROM core.team_schedule b
            WHERE b.espn_game_id = a.espn_game_id
              AND b.pro_team_id = a.opponent_pro_team_id
              AND b.opponent_pro_team_id = a.pro_team_id
              AND b.game_date = a.game_date)"""),

    Check("core.team_schedule", "team and opponent names are filled in (ref.pro_teams join)", """
        SELECT espn_game_id, pro_team_id, opponent_pro_team_id, team, opponent
        FROM core.team_schedule WHERE team IS NULL OR opponent IS NULL"""),

    Check("core.team_schedule", "no team plays itself", """
        SELECT espn_game_id, team FROM core.team_schedule WHERE pro_team_id = opponent_pro_team_id"""),

    Check("core.team_schedule", "exactly one opening night (null prev_game_date) per team-season", """
        SELECT season, team, count(*) FILTER (WHERE prev_game_date IS NULL) AS null_prev
        FROM core.team_schedule GROUP BY season, team
        HAVING count(*) FILTER (WHERE prev_game_date IS NULL) <> 1"""),

    Check("core.team_schedule", "previous games come before this game", """
        SELECT espn_game_id, team, game_date, prev_game_date, prev_game_date_any_season
        FROM core.team_schedule
        WHERE prev_game_date >= game_date OR prev_game_date_any_season >= game_date"""),

    Check("core.team_schedule", "in-season and any-season previous games agree after opening night", """
        SELECT espn_game_id, team, game_date, prev_game_date, prev_game_date_any_season
        FROM core.team_schedule
        WHERE prev_game_date IS NOT NULL AND prev_game_date <> prev_game_date_any_season"""),

    Check("core.team_schedule", "known answer: game 401910034 is NYK home on a back-to-back, IND away not", """
        SELECT e.team, e.is_home AS want_home, e.b2b AS want_b2b, t.is_home, t.is_back_to_back
        FROM (VALUES ('NYK', true, true), ('IND', false, false)) AS e(team, is_home, b2b)
        LEFT JOIN core.team_schedule t ON t.espn_game_id = 401910034 AND t.team = e.team
        WHERE t.team IS NULL OR t.is_home <> e.is_home OR t.is_back_to_back <> e.b2b"""),

    Check("core.team_schedule", "games per team-season between 80 and 85", """
        SELECT season, team, count(*) AS games
        FROM core.team_schedule GROUP BY season, team
        HAVING count(*) NOT BETWEEN 80 AND 85""", severity="warn"),
    # 82 regular-season games, plus NBA Cup knockout games (up to 85 seen). The current
    # season shows 80 until the Cup knockout games are scheduled.

    Check("core.team_schedule", "no missing fantasy week between a season's first and last fantasy week", """
        WITH span AS (
            SELECT season, min(game_date) AS first_day, max(game_date) AS last_day
            FROM core.team_schedule WHERE matchup_period IS NOT NULL GROUP BY season)
        SELECT t.season, t.game_date, t.team
        FROM core.team_schedule t JOIN span USING (season)
        WHERE t.matchup_period IS NULL AND t.game_date BETWEEN span.first_day AND span.last_day""",
        severity="warn"),

    # ---- core.matchups / core.team_matchups: one row per matchup / per team per matchup ----
    Check("core.matchups", "is_playoff is filled in (filters on it silently drop null rows)", """
        SELECT season, matchup_id FROM core.matchups WHERE is_playoff IS NULL"""),

    Check("core.matchups", "every team plays exactly once in each regular-season week", """
        SELECT tm.season, tm.matchup_period, count(*) AS rows, count(DISTINCT tm.team_id) AS teams
        FROM core.team_matchups tm JOIN core.seasons s USING (season)
        WHERE NOT tm.is_playoff
        GROUP BY tm.season, tm.matchup_period, s.num_teams
        HAVING count(*) <> s.num_teams OR count(DISTINCT tm.team_id) <> s.num_teams"""),

    Check("core.matchups", "category leagues: a decided matchup splits every category", """
        SELECT m.season, m.matchup_id, m.home_cat_wins, m.away_cat_wins, m.cat_ties
        FROM core.matchups m
        JOIN core.seasons s USING (season)
        JOIN (SELECT season, count(*) AS n FROM core.scoring_items GROUP BY season) c USING (season)
        WHERE s.scoring_type = 'H2H_MOST_CATEGORIES' AND m.winner IN ('HOME', 'AWAY', 'TIE')
          AND m.home_cat_wins + m.away_cat_wins + m.cat_ties <> c.n"""),

    # Playoffs are excluded: ESPN breaks ties for the higher seed (2022 week 22, 4-4-1) and
    # awarded the 0-0 weeks of 2020 (NBA shut down for COVID) the same way.
    Check("core.matchups", "regular-season winner matches the score", """
        SELECT m.season, m.matchup_id, m.winner, m.home_points, m.away_points,
               m.home_cat_wins, m.away_cat_wins
        FROM core.matchups m JOIN core.seasons s USING (season)
        WHERE NOT m.is_playoff AND m.winner IN ('HOME', 'AWAY', 'TIE')
          AND m.winner <> CASE
                WHEN s.scoring_type = 'H2H_POINTS' THEN
                    CASE WHEN m.home_points > m.away_points THEN 'HOME'
                         WHEN m.home_points < m.away_points THEN 'AWAY' ELSE 'TIE' END
                ELSE
                    CASE WHEN m.home_cat_wins > m.away_cat_wins THEN 'HOME'
                         WHEN m.home_cat_wins < m.away_cat_wins THEN 'AWAY' ELSE 'TIE' END
              END"""),

    Check("core.matchups", "team records in core.teams match regular-season results", """
        SELECT t.season, t.team_id, t.wins, t.losses, t.ties, r.w, r.l, r.t
        FROM core.teams t
        JOIN (SELECT season, team_id,
                     count(*) FILTER (WHERE result = 'W') AS w,
                     count(*) FILTER (WHERE result = 'L') AS l,
                     count(*) FILTER (WHERE result = 'T') AS t
              FROM core.team_matchups WHERE NOT is_playoff GROUP BY season, team_id) r
          USING (season, team_id)
        WHERE (t.wins, t.losses, t.ties) <> (r.w, r.l, r.t)"""),

    # ---- core.player_days: one row per fantasy team per player per day ----
    Check("core.player_days", "one row per season, day, team and player", """
        SELECT season, scoring_period, team_id, player_id, count(*)
        FROM core.player_days GROUP BY season, scoring_period, team_id, player_id
        HAVING count(*) > 1"""),

    Check("core.player_days", "every day from the first to the last loaded has every team", """
        WITH span AS (SELECT season, min(scoring_period) AS lo, max(scoring_period) AS hi
                      FROM core.player_days GROUP BY season),
        days AS (SELECT span.season, d AS scoring_period
                 FROM span CROSS JOIN LATERAL generate_series(span.lo, span.hi) d)
        SELECT days.season, days.scoring_period, count(DISTINCT pd.team_id) AS teams, s.num_teams
        FROM days
        JOIN core.seasons s USING (season)
        LEFT JOIN core.player_days pd USING (season, scoring_period)
        GROUP BY days.season, days.scoring_period, s.num_teams
        HAVING count(DISTINCT pd.team_id) <> s.num_teams"""),

    # Category seasons only: the 2020-21 points leagues had more starting slots.
    Check("core.player_days", "category leagues: at most 7 starters per team per day", """
        SELECT pd.season, pd.scoring_period, pd.team_id, count(*) AS starters
        FROM core.player_days pd JOIN core.seasons s USING (season)
        WHERE pd.is_starter AND s.scoring_type = 'H2H_MOST_CATEGORIES'
        GROUP BY pd.season, pd.scoring_period, pd.team_id
        HAVING count(*) > 7"""),

    # ---- core.player_games: one row per NBA player per game (stats.nba.com) ----
    Check("core.player_games", "one row per game and player", """
        SELECT game_id, nba_player_id, count(*)
        FROM core.player_games GROUP BY game_id, nba_player_id HAVING count(*) > 1"""),

    Check("core.player_games", "box scores add up (makes <= attempts, PTS = 2*FGM + 3PM + FTM, ...)", """
        SELECT season, game_id, player_name, pts, fgm, fga, fg3m, fg3a, ftm, fta, oreb, dreb, reb
        FROM core.player_games
        WHERE fgm > fga OR ftm > fta OR fg3m > fg3a OR fg3m > fgm
           OR pts <> 2 * fgm + fg3m + ftm OR oreb + dreb <> reb
           OR least(pts, reb, ast, stl, blk, tov, fgm, fga, ftm, fta, fg3m, fg3a) < 0"""),

    Check("core.player_games", "regular-season games map to a fantasy day", """
        SELECT season, game_id, game_date, player_name
        FROM core.player_games
        WHERE season_type = 'Regular Season' AND scoring_period IS NULL"""),

    # Latest season only (core.seasons.is_active is true for every season, so it can't be used).
    # Past seasons keep known gaps: COVID postponements (Dec 2021), the LA fires (Jan 2025)
    # and NBA Cup knockout games.
    Check("core.player_games", "latest season: NBA logs have every game ESPN scheduled, by date", """
        WITH active AS (SELECT max(season) AS season FROM core.seasons),
        sched AS (SELECT season, game_date, count(*) / 2 AS games
                  FROM core.team_schedule
                  WHERE season IN (SELECT season FROM active) AND game_date < current_date
                  GROUP BY season, game_date),
        logs AS (SELECT season, game_date, count(DISTINCT game_id) AS games
                 FROM core.player_games
                 WHERE season IN (SELECT season FROM active) AND season_type = 'Regular Season'
                 GROUP BY season, game_date)
        SELECT season, game_date, sched.games AS scheduled, logs.games AS logged
        FROM sched FULL JOIN logs USING (season, game_date)
        WHERE sched.games IS DISTINCT FROM logs.games""",
        severity="warn"),

    # ---- raw.espn_injury_daily: one row per day per player (append-only, filled by the loader) ----
    Check("raw.espn_injury_daily", "one row per snapshot date and player", """
        SELECT snapshot_date, espn_player_id, count(*)
        FROM raw.espn_injury_daily GROUP BY snapshot_date, espn_player_id HAVING count(*) > 1"""),

    # Every load of the current season writes the pool it stored in raw.espn_players to the
    # snapshot in the same transaction, so each of those players has a row for that date.
    # fetched_at is the transaction start, a few seconds before ESPN answered (captured_at),
    # so a load just before midnight Eastern lands on the next day.
    Check("raw.espn_injury_daily", "current season: the latest player-pool load has a snapshot", """
        WITH pool AS (
            SELECT season, player_id, (fetched_at AT TIME ZONE 'America/New_York')::date AS load_date
            FROM raw.espn_players WHERE season = (SELECT max(season) FROM raw.espn_players))
        SELECT pool.* FROM pool
        WHERE NOT EXISTS (SELECT 1 FROM raw.espn_injury_daily i
                          WHERE i.snapshot_date IN (pool.load_date, pool.load_date + 1)
                            AND i.espn_player_id = pool.player_id)"""),

    Check("raw.espn_injury_daily", "snapshot_date is the Eastern date of the captures, season is the one under way", """
        SELECT snapshot_date, espn_player_id, season, first_captured_at, captured_at
        FROM raw.espn_injury_daily
        WHERE snapshot_date <> (captured_at AT TIME ZONE 'America/New_York')::date
           OR snapshot_date <> (first_captured_at AT TIME ZONE 'America/New_York')::date
           OR first_captured_at > captured_at
           OR season <> extract(year FROM snapshot_date)::int
                        + (extract(month FROM snapshot_date) >= 8)::int"""),

    Check("raw.espn_injury_daily", "injury tags are ones seen before (ACTIVE, DAY_TO_DAY, OUT, SUSPENSION)", """
        SELECT injury_status, count(*) AS rows, max(snapshot_date) AS last_seen
        FROM raw.espn_injury_daily
        WHERE injury_status NOT IN ('ACTIVE', 'DAY_TO_DAY', 'OUT', 'SUSPENSION')
        GROUP BY injury_status""", severity="warn"),

    # ---- ml.player_projections: served by fbb.ml.score after each refresh (warn: a refresh still succeeds) ----
    Check("ml.player_projections", "scored within the last 36 hours while NBA games are scheduled", """
        SELECT max(scored_at) AS last_scored FROM ml.player_projections
        HAVING coalesce(max(scored_at), '-infinity') < now() - interval '36 hours'
           AND EXISTS (SELECT 1 FROM core.team_schedule
                       WHERE game_date BETWEEN current_date AND current_date + 7)""", severity="warn",
          requires="ml.player_projections"),

    Check("ml.player_projections", "every team playing today has projections for today", """
        SELECT DISTINCT core.nba_team_abbrev(s.team) AS team, s.game_date
        FROM core.team_schedule s
        WHERE s.game_date = (now() AT TIME ZONE 'America/New_York')::date
          AND NOT EXISTS (SELECT 1 FROM ml.player_projections p
                          WHERE p.game_date = s.game_date AND p.team = core.nba_team_abbrev(s.team)
                            AND p.model_version <> 'v0')""", severity="warn",
          requires="ml.player_projections"),
]

SHOW_ROWS = 5


def run(only=None):
    """Run the checks (optionally only tables whose name contains `only`).
    Prints a report; returns True if no error-level check failed."""
    checks = [c for c in CHECKS if not only or only in c.table]
    if not checks:
        print(f"no checks match {only!r}")
        return False
    errors = 0
    with get_conn() as conn, conn.cursor() as cur:
        table = None
        for c in checks:
            if c.table != table:
                table = c.table
                print(f"\n{table}")
            if c.requires:
                cur.execute("SELECT to_regclass(%s)", (c.requires,))
                if cur.fetchone()[0] is None:
                    label = "FAIL" if c.severity == "error" else "warn"
                    errors += c.severity == "error"
                    print(f"  {label}  {c.name}  ({c.requires} does not exist)")
                    continue
            cur.execute(f"SELECT * FROM ({c.sql}) bad LIMIT {SHOW_ROWS + 1}")
            bad = cur.fetchall()
            if not bad:
                print(f"  pass  {c.name}")
                continue
            cur.execute(f"SELECT count(*) FROM ({c.sql}) bad")
            n = cur.fetchone()[0]
            label = "FAIL" if c.severity == "error" else "warn"
            errors += c.severity == "error"
            print(f"  {label}  {c.name}  ({n} rows)")
            for row in bad[:SHOW_ROWS]:
                print(f"          {row}")
    print(f"\n{len(checks)} checks, {errors} failed")
    return errors == 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    return run(argv[0] if argv else None)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
