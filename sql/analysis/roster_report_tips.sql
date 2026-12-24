-- The dashboard's Roster tab: when each NBA team tips off today (one row per team playing), to tell which games had
-- started when the data was refreshed. core.team_schedule keeps only the date.
WITH params AS (
    SELECT 2027 AS season, date '2026-12-23' AS today
),
games AS (
    SELECT DISTINCT (g ->> 'id')::bigint AS espn_game_id, to_timestamp((g ->> 'date')::bigint / 1000.0) AS tip
    FROM raw.espn_pro_schedule r
    JOIN params ON params.season = r.season
    CROSS JOIN LATERAL jsonb_array_elements(r.payload -> 'settings' -> 'proTeams') t
    CROSS JOIN LATERAL jsonb_each(t -> 'proGamesByScoringPeriod') sp
    CROSS JOIN LATERAL jsonb_array_elements(sp.value) g
)
SELECT core.nba_team_abbrev(s.team) AS team, min(games.tip) AS tip
FROM core.team_schedule s
JOIN params ON params.season = s.season AND s.game_date = params.today::date    -- read_query passes dates as text
JOIN games USING (espn_game_id)
WHERE NOT s.postponed
GROUP BY 1
ORDER BY 2, 1;
