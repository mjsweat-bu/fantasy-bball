-- The dashboard's Roster tab: the fantasy matchups still to finish, one row per team x matchup, with the totals so far
-- (zeros before it starts) and the dates it covers.
WITH params AS (
    SELECT 2027 AS season, date '2026-12-23' AS today
),
dates AS (
    SELECT s.matchup_period, min(s.game_date) AS first_day, max(s.game_date) AS last_day
    FROM core.team_schedule s
    JOIN params ON params.season = s.season
    WHERE s.matchup_period IS NOT NULL
    GROUP BY 1
),
sides AS (
    SELECT m.season, m.matchup_id, m.matchup_period, m.home_team_id AS team_id, m.away_team_id AS opp_team_id FROM core.matchups m
    UNION ALL
    SELECT m.season, m.matchup_id, m.matchup_period, m.away_team_id, m.home_team_id FROM core.matchups m
),
totals AS (
    SELECT c.matchup_id, c.team_id, jsonb_object_agg(c.stat_name, c.value) AS stats
    FROM core.matchup_categories c
    JOIN params ON params.season = c.season
    GROUP BY 1, 2
)
SELECT
    s.team_id, s.opp_team_id, s.matchup_period, d.first_day, d.last_day,
    coalesce(t.stats, '{}'::jsonb) AS stats
FROM sides s
JOIN params      ON params.season = s.season
JOIN dates d     ON d.matchup_period = s.matchup_period
LEFT JOIN totals t ON t.matchup_id = s.matchup_id AND t.team_id = s.team_id
WHERE s.team_id IS NOT NULL AND s.opp_team_id IS NOT NULL
  AND d.last_day >= params.today::date       -- read_query passes dates as text
ORDER BY s.matchup_period, s.team_id;
