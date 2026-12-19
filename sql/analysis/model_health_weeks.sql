-- ESPN fantasy weeks (matchup periods) of a season with their first and last NBA game day, so the
-- Model health panel groups days by the league's weeks, not by weekday.
WITH params AS (
    SELECT 2027 AS season
)
SELECT ts.matchup_period, min(ts.game_date) AS first_day, max(ts.game_date) AS last_day
FROM core.team_schedule ts, params
WHERE ts.season = params.season AND ts.matchup_period IS NOT NULL
GROUP BY ts.matchup_period
ORDER BY ts.matchup_period;
