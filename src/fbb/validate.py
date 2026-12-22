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

    Check("core.team_schedule", "the two sides of a game agree on teams, date and postponed", """
        SELECT a.espn_game_id, a.team, a.opponent, a.game_date, a.postponed
        FROM core.team_schedule a
        WHERE NOT EXISTS (
            SELECT 1 FROM core.team_schedule b
            WHERE b.espn_game_id = a.espn_game_id
              AND b.pro_team_id = a.opponent_pro_team_id
              AND b.opponent_pro_team_id = a.pro_team_id
              AND b.game_date = a.game_date
              AND b.postponed = a.postponed)"""),

    Check("core.team_schedule", "team and opponent names are filled in (ref.pro_teams join)", """
        SELECT espn_game_id, pro_team_id, opponent_pro_team_id, team, opponent
        FROM core.team_schedule WHERE team IS NULL OR opponent IS NULL"""),

    Check("core.team_schedule", "no team plays itself", """
        SELECT espn_game_id, team FROM core.team_schedule WHERE pro_team_id = opponent_pro_team_id"""),

    # Postponed games (still in ESPN's schedule under their first date) are left out of every count of games.
    Check("core.team_schedule", "exactly one opening night (null prev_game_date) per team-season", """
        SELECT season, team, count(*) FILTER (WHERE prev_game_date IS NULL) AS null_prev
        FROM core.team_schedule WHERE NOT postponed GROUP BY season, team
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

    Check("core.team_schedule", "rest skips postponed games: none is a previous game, and their own rest columns are empty", """
        SELECT t.espn_game_id, t.team, t.game_date, t.postponed, t.prev_game_date, t.prev_game_date_any_season
        FROM core.team_schedule t
        WHERE (t.postponed AND (t.prev_game_date IS NOT NULL OR t.prev_game_date_any_season IS NOT NULL
                                OR t.is_back_to_back))
           OR EXISTS (SELECT 1 FROM core.team_schedule p
                      WHERE p.postponed AND p.pro_team_id = t.pro_team_id
                        AND p.game_date IN (t.prev_game_date, t.prev_game_date_any_season))"""),

    # The make-up game was a fake back-to-back while the postponed one counted as GSW's and MIN's previous game.
    Check("core.team_schedule", "known answer: 401810499 (MIN-GSW, 2026-01-24) is postponed, and its make-up 401857824 the next day isn't a back-to-back", """
        SELECT e.espn_game_id, e.postponed AS want_postponed, t.team, t.postponed, t.is_back_to_back
        FROM (VALUES (401810499, true), (401857824, false)) AS e(espn_game_id, postponed)
        LEFT JOIN core.team_schedule t USING (espn_game_id)
        WHERE t.team IS NULL OR t.postponed <> e.postponed OR t.is_back_to_back"""),

    Check("core.team_schedule", "games per team-season between 80 and 85", """
        SELECT season, team, count(*) AS games
        FROM core.team_schedule WHERE NOT postponed GROUP BY season, team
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

    # fbb.ingest skips a day ESPN answers without matchups and says nothing, so a stale or short ESPN load
    # shows here: the last fantasy day with NBA games that's over (from 6 AM Eastern the next morning, after
    # late West Coast games) must be loaded. Latest season, fantasy season only (first..final scoring
    # period), in season only (a game day in the last 10 days).
    Check("core.player_days", "latest season: loaded through the last fantasy day with NBA games that's over", """
        WITH active AS (SELECT * FROM core.seasons WHERE season = (SELECT max(season) FROM core.seasons)),
        nba_today AS (SELECT ((now() AT TIME ZONE 'America/New_York') - interval '6 hours')::date AS d),
        last_day AS (SELECT t.season, t.game_date, t.scoring_period
                     FROM core.team_schedule t, active a, nba_today n
                     WHERE t.season = a.season
                       AND t.scoring_period BETWEEN a.first_scoring_period AND a.final_scoring_period
                       AND t.game_date < n.d AND t.game_date >= n.d - 10
                     ORDER BY t.game_date DESC LIMIT 1)
        SELECT l.season, l.game_date, l.scoring_period AS should_reach,
               (SELECT max(pd.scoring_period) FROM core.player_days pd WHERE pd.season = l.season) AS loaded_through
        FROM last_day l
        WHERE NOT EXISTS (SELECT 1 FROM core.player_days pd
                          WHERE pd.season = l.season AND pd.scoring_period >= l.scoring_period)"""),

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

    # Latest season only (core.seasons.is_active is true for every season, so it can't be used); with
    # postponed games left out, 2022-2026 match on every date too. Dates are Eastern (current_date is UTC
    # on Neon), and both sides stop before today, so a game that finishes and loads today isn't flagged.
    Check("core.player_games", "latest season: box scores (stats.nba.com, else the ESPN fallback) have every game ESPN scheduled, by date", """
        WITH active AS (SELECT max(season) AS season FROM core.seasons),
        today AS (SELECT (now() AT TIME ZONE 'America/New_York')::date AS d),
        sched AS (SELECT season, game_date, count(*) / 2 AS games
                  FROM core.team_schedule
                  WHERE season IN (SELECT season FROM active) AND NOT postponed
                    AND game_date < (SELECT d FROM today)
                  GROUP BY season, game_date),
        logs AS (SELECT season, game_date, count(DISTINCT game_id) AS games
                 FROM core.player_games
                 WHERE season IN (SELECT season FROM active) AND season_type = 'Regular Season'
                   AND game_date < (SELECT d FROM today)
                 GROUP BY season, game_date)
        SELECT season, game_date, sched.games AS scheduled, logs.games AS logged
        FROM sched FULL JOIN logs USING (season, game_date)
        WHERE sched.games IS DISTINCT FROM logs.games""",
        severity="warn"),

    # The warning above can't stop a stale load: fbb.refresh only warns when stats.nba.com is blocked, and
    # again when the ESPN fallback fails too. The last NBA game day that's over (from 6 AM Eastern the next
    # morning, after late West Coast games and overtime) needs box scores for at least half its games,
    # postponed games aside. Days without games (Christmas Eve, the All-Star break) are skipped. Latest
    # season, in season only: no game day in the last 10 days (the off-season) means nothing to check.
    Check("core.player_games", "latest season: the last NBA game day that's over has box scores for at least half its games", """
        WITH active AS (SELECT max(season) AS season FROM core.seasons),
        nba_today AS (SELECT ((now() AT TIME ZONE 'America/New_York') - interval '6 hours')::date AS d),
        last_day AS (SELECT t.game_date, count(*) / 2 AS games
                     FROM core.team_schedule t, active a, nba_today n
                     WHERE t.season = a.season AND NOT t.postponed
                       AND t.game_date < n.d AND t.game_date >= n.d - 10
                     GROUP BY t.game_date
                     ORDER BY t.game_date DESC LIMIT 1)
        SELECT l.game_date, l.games AS scheduled, count(DISTINCT p.game_id) AS logged
        FROM last_day l LEFT JOIN core.player_games p ON p.game_date = l.game_date
        GROUP BY l.game_date, l.games
        HAVING count(DISTINCT p.game_id) < 0.5 * l.games"""),

    Check("core.player_games", "one source per game: no team-date has rows from both stats.nba.com and ESPN", """
        SELECT game_date, team, array_agg(DISTINCT source) AS sources, count(DISTINCT game_id) AS games
        FROM core.player_games GROUP BY game_date, team HAVING count(DISTINCT game_id) > 1"""),

    Check("core.player_games", "one row per player per date across sources", """
        SELECT nba_player_id, game_date, array_agg(source) AS sources, count(*)
        FROM core.player_games GROUP BY nba_player_id, game_date HAVING count(*) > 1"""),

    # ---- core.espn_box_scores: ESPN box scores, the fallback for games stats.nba.com hasn't delivered ----
    Check("core.espn_box_scores", "every stat parsed (core.int_or_null gave no nulls)", """
        SELECT espn_game_id, espn_player_id, player_name
        FROM core.espn_box_scores
        WHERE num_nulls(minutes, pts, reb, oreb, dreb, ast, stl, blk, tov, fg3m, fg3a, fgm, fga, ftm, fta,
                        pf, plus_minus, season_type, team, opponent) > 0""", requires="core.espn_box_scores"),

    # An ESPN athlete with no stats.nba.com history (a debut while stats.nba.com is down) is left out of
    # core.player_games. Fix: his NBA id (nba.com/player/<id>) into ref.player_xwalk_manual, then --skip-load.
    Check("core.espn_box_scores", "fallback players map to an NBA player id", """
        SELECT espn_game_id, game_date, espn_player_id, player_name, team, minutes
        FROM core.espn_box_scores WHERE NOT in_nba_logs AND nba_player_id IS NULL""", severity="warn", requires="core.espn_box_scores"),

    # Games where both sources exist must list the same players: a gap here is a DNP or mapping
    # difference that would skew the ML features when ESPN fills in.
    Check("core.espn_box_scores", "where stats.nba.com has the game too, both list the same players", """
        WITH e AS (SELECT * FROM core.espn_box_scores WHERE in_nba_logs),
        n AS (SELECT * FROM core.player_games
              WHERE source = 'stats.nba.com' AND (game_date, team) IN (SELECT game_date, team FROM e))
        SELECT coalesce(e.game_date, n.game_date) AS game_date, coalesce(e.team, n.team) AS team,
               e.espn_player_id, n.nba_player_id, coalesce(e.player_name, n.player_name) AS player_name,
               e.minutes AS espn_min, n.minutes AS nba_min
        FROM e FULL JOIN n ON n.nba_player_id = e.nba_player_id AND n.game_date = e.game_date
        WHERE e.espn_game_id IS NULL OR n.game_id IS NULL""", severity="warn", requires="core.espn_box_scores"),

    # Stat corrections and ESPN's minute rounding make a few rows differ (2026-12: 98.8% of rows equal on
    # all 12, minutes within 1 on all but one game); a lower rate means ESPN's format changed.
    Check("core.espn_box_scores", "where stats.nba.com has the game too, >= 97% of rows agree on minutes and the 11 stats", """
        SELECT count(*) AS rows, avg((e.minutes = n.minutes AND e.pts = n.pts AND e.reb = n.reb AND e.ast = n.ast
                                     AND e.stl = n.stl AND e.blk = n.blk AND e.tov = n.tov AND e.fg3m = n.fg3m
                                     AND e.fgm = n.fgm AND e.fga = n.fga AND e.ftm = n.ftm AND e.fta = n.fta)::int) AS agree
        FROM core.espn_box_scores e
        JOIN core.player_games n ON n.source = 'stats.nba.com' AND n.nba_player_id = e.nba_player_id
                                AND n.game_date = e.game_date
        WHERE e.in_nba_logs
        HAVING avg((e.minutes = n.minutes AND e.pts = n.pts AND e.reb = n.reb AND e.ast = n.ast
                    AND e.stl = n.stl AND e.blk = n.blk AND e.tov = n.tov AND e.fg3m = n.fg3m
                    AND e.fgm = n.fgm AND e.fga = n.fga AND e.ftm = n.ftm AND e.fta = n.fta)::int) < 0.97""",
        severity="warn", requires="core.espn_box_scores"),

    # The fallback is a stopgap: rows ESPN supplies days ago mean stats.nba.com still isn't loading.
    Check("core.player_games", "ESPN fallback is temporary: no ESPN-sourced game older than 3 days", """
        SELECT game_date, count(DISTINCT game_id) AS games
        FROM core.player_games
        WHERE source = 'espn' AND game_date < (now() AT TIME ZONE 'America/New_York')::date - 3
        GROUP BY game_date""", severity="warn"),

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

    # ---- raw.espn_game_odds / core.game_odds: DraftKings lines, ESPN BET for 2025 (fbb.ingest_odds) ----
    Check("raw.espn_game_odds", "the stored item is the season's book (ESPN BET in 2025, else DraftKings) and its teams are the scheduled ones", """
        WITH sched AS (SELECT espn_game_id,
                              max(pro_team_id) FILTER (WHERE is_home)     AS home_id,
                              max(pro_team_id) FILTER (WHERE NOT is_home) AS away_id
                       FROM core.team_schedule GROUP BY espn_game_id)
        SELECT o.espn_game_id, o.payload #>> '{provider,name}' AS provider, s.home_id, s.away_id,
               o.payload #>> '{homeTeamOdds,team,id}' AS odds_home, o.payload #>> '{awayTeamOdds,team,id}' AS odds_away
        FROM raw.espn_game_odds o JOIN sched s USING (espn_game_id)
        WHERE o.payload IS NOT NULL
          AND (o.payload #>> '{provider,name}' IS DISTINCT FROM
                   CASE WHEN o.season = 2025 THEN 'ESPN BET' ELSE 'DraftKings' END   -- keep in step with ingest_odds.BOOKS
               OR (o.payload #>> '{homeTeamOdds,team,id}')::int IS DISTINCT FROM s.home_id
               OR (o.payload #>> '{awayTeamOdds,team,id}')::int IS DISTINCT FROM s.away_id)""",
        requires="raw.espn_game_odds"),
    # The top-level spread is the home team's line: negative exactly when ESPN flags the home side favorite.
    Check("raw.espn_game_odds", "sign convention: spread < 0 means the home team is the favorite", """
        SELECT espn_game_id, payload ->> 'details' AS details, payload ->> 'spread' AS spread,
               payload #>> '{homeTeamOdds,favorite}' AS home_favorite
        FROM raw.espn_game_odds
        WHERE payload IS NOT NULL AND (payload ->> 'spread')::numeric <> 0
          AND ((payload ->> 'spread')::numeric < 0) IS DISTINCT FROM (payload #>> '{homeTeamOdds,favorite}')::boolean""",
        severity="warn", requires="raw.espn_game_odds"),
    Check("core.game_odds", "one row per game and team, and the two sides mirror (spreads opposite, same total)", """
        SELECT a.espn_game_id, a.team, a.spread_close, b.spread_close AS opp_spread,
               a.total_close, b.total_close AS opp_total, a.win_prob + b.win_prob AS prob_sum
        FROM core.game_odds a
        LEFT JOIN core.game_odds b ON b.espn_game_id = a.espn_game_id AND b.pro_team_id <> a.pro_team_id
        WHERE b.espn_game_id IS NULL
           OR a.spread_close IS DISTINCT FROM -b.spread_close
           OR a.total_close IS DISTINCT FROM b.total_close
           OR abs(a.win_prob + b.win_prob - 1) > 0.0002""", requires="core.game_odds"),
    Check("core.game_odds", "spreads and totals in sane ranges (|spread| <= 25, total 180-270)", """
        SELECT espn_game_id, team, game_date, spread_open, spread_close, total_open, total_close
        FROM core.game_odds
        WHERE abs(spread_close) > 25 OR abs(spread_open) > 25
           OR total_close NOT BETWEEN 180 AND 270 OR total_open NOT BETWEEN 180 AND 270""",
        severity="warn", requires="core.game_odds"),   # partial lines (a null total or spread) are known: data_contracts.md
    # Played games only. Seasons start in 2022 with core.team_schedule. The known gap is left out so a real drop
    # shows: 2026 has DraftKings on ESPN from 2025-11-25 on (2025 is ESPN BET, and covered).
    Check("core.game_odds", "at least 90% of played games each season have a line", """
        SELECT t.season, count(DISTINCT t.espn_game_id) AS games,
               count(DISTINCT g.espn_game_id) AS with_line,
               round(100.0 * count(DISTINCT g.espn_game_id) / count(DISTINCT t.espn_game_id), 1) AS pct
        FROM core.team_schedule t
        LEFT JOIN core.game_odds g USING (espn_game_id, pro_team_id)
        WHERE t.game_date < (now() AT TIME ZONE 'America/New_York')::date AND NOT t.postponed
          AND NOT (t.season = 2026 AND t.game_date < DATE '2025-11-25')
        GROUP BY t.season
        HAVING count(DISTINCT g.espn_game_id) < 0.9 * count(DISTINCT t.espn_game_id)""",
        severity="warn", requires="core.game_odds"),
    Check("core.game_odds", "known answer: 401585184 (NO @ DAL, 2024-01-15) closed NO -4.5, total 236.5", """
        SELECT e.team, e.spread, e.implied, g.spread_close, g.total_close, g.implied_pts_close
        FROM (VALUES ('NOP', -4.5, 120.5), ('DAL', 4.5, 116.0)) AS e(team, spread, implied)
        LEFT JOIN core.game_odds g ON g.espn_game_id = 401585184 AND g.team = e.team
        WHERE g.team IS NULL OR g.spread_close <> e.spread OR g.total_close <> 236.5
           OR g.implied_pts_close <> e.implied""", requires="core.game_odds"),
    # ---- ml.player_projections: served by fbb.ml.score after each refresh (warn: a refresh still succeeds) ----
    Check("ml.player_projections", "scored within the last 36 hours while NBA games are scheduled", """
        SELECT max(scored_at) AS last_scored FROM ml.player_projections
        HAVING coalesce(max(scored_at), '-infinity') < now() - interval '36 hours'
           AND EXISTS (SELECT 1 FROM core.team_schedule
                       WHERE game_date BETWEEN (now() AT TIME ZONE 'America/New_York')::date
                                           AND (now() AT TIME ZONE 'America/New_York')::date + 7)""", severity="warn",
          requires="ml.player_projections"),

    Check("ml.player_projections", "every team playing today has projections for today", """
        SELECT DISTINCT core.nba_team_abbrev(s.team) AS team, s.game_date
        FROM core.team_schedule s
        WHERE s.game_date = (now() AT TIME ZONE 'America/New_York')::date
          AND NOT EXISTS (SELECT 1 FROM ml.player_projections p
                          WHERE p.game_date = s.game_date AND p.team = core.nba_team_abbrev(s.team)
                            AND p.model_version <> 'v0')""", severity="warn",
          requires="ml.player_projections"),

    # ---- ml.breakout_alerts: scored by fbb.ml.breakout after each refresh (warn, likewise) ----
    Check("ml.breakout_alerts", "scored within the last 36 hours while NBA games are being played", """
        SELECT max(scored_at) AS last_scored FROM ml.breakout_alerts
        HAVING coalesce(max(scored_at), '-infinity') < now() - interval '36 hours'
           AND EXISTS (SELECT 1 FROM core.player_games
                       WHERE season_type = 'Regular Season'
                         AND game_date >= (now() AT TIME ZONE 'America/New_York')::date - 3)
           -- nothing is scored in the season's first 21 or last 28 days (fbb.ml.breakout.in_season)
           AND EXISTS (SELECT 1 FROM ref.espn_scoring_dates GROUP BY season
                       HAVING (now() AT TIME ZONE 'America/New_York')::date
                              BETWEEN min(game_date) + 23 AND max(game_date) - 27)""", severity="warn",
          requires="ml.breakout_alerts"),

    Check("ml.breakout_alerts", "ranks run 1, 2, 3, ... within each day and chances are between 0 and 1", """
        SELECT asof_date, count(rank) AS ranked, max(rank) AS last_rank, min(chance) AS lo, max(chance) AS hi
        FROM ml.breakout_alerts GROUP BY asof_date
        HAVING count(rank) <> coalesce(max(rank), 0) OR count(DISTINCT rank) <> count(rank)
            OR min(chance) < 0 OR max(chance) > 1""", severity="warn", requires="ml.breakout_alerts"),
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
