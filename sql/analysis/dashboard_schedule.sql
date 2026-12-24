-- A fantasy team's roster x the next NBA game days: who plays when (dashboard schedule grid).
-- One row per rostered player per game day; opponent is null when his NBA team is off.
-- Rosters are as of the last refresh (core.rosters.as_of).
-- Only days with a fantasy week: ESPN says which week a playoff day belongs to once that round is set, and never
-- after the fantasy season (from mid-February on, the next two weeks include such days).
WITH params AS (
    SELECT 2027 AS season, 4 AS team_id, 14 AS days_ahead
),
today AS (
    SELECT (now() AT TIME ZONE 'America/New_York')::date AS d       -- NBA days are US Eastern
),
days AS (
    SELECT ts.game_date, ts.scoring_period, ts.matchup_period, count(*) / 2 AS nba_games
    FROM core.team_schedule ts, params, today
    WHERE ts.season = params.season
      AND ts.game_date BETWEEN today.d AND today.d + params.days_ahead
      AND ts.matchup_period IS NOT NULL
    GROUP BY ts.game_date, ts.scoring_period, ts.matchup_period
),
roster AS (
    SELECT r.player_id, r.player_name, r.lineup_slot, r.injury_status, p.pro_team, r.as_of
    FROM core.rosters r
    JOIN params ON params.season = r.season AND params.team_id = r.team_id
    LEFT JOIN core.players p ON p.player_id = r.player_id
)
SELECT
    d.game_date, d.scoring_period, d.matchup_period, d.nba_games,
    r.player_id, r.player_name, r.lineup_slot, r.injury_status, r.pro_team, r.as_of,
    ts.opponent, ts.is_home, ts.is_back_to_back
FROM days d
CROSS JOIN roster r
LEFT JOIN core.team_schedule ts
       ON ts.season = (SELECT season FROM params) AND ts.game_date = d.game_date AND ts.team = r.pro_team
ORDER BY d.game_date, r.player_name;
