-- The dashboard's Breakout watch: the newest scored day of ml.breakout_alerts, best chance first, without players
-- picked up or ruled out since. Owner and injury tag as of the last refresh (core.rosters, core.players).
WITH params AS (
    SELECT 2027 AS season
)
SELECT
    b.asof_date, b.espn_player_id, b.nba_player_id, b.player_name, b.team, b.chance,
    b.td_minutes, b.l5_minutes, b.td_z, b.l5_z, b.n_td, b.teammates_out, b.scored_at,
    p.injury_status,
    array_to_string(ARRAY(SELECT pos FROM unnest(ARRAY['PG', 'SG', 'SF', 'PF', 'C']) pos
                          WHERE pos = ANY (p.eligible_positions)), ',') AS positions
FROM ml.breakout_alerts b
JOIN params            ON params.season = b.season
LEFT JOIN core.players p ON p.player_id = b.espn_player_id
WHERE b.asof_date = (SELECT max(a.asof_date) FROM ml.breakout_alerts a WHERE a.season = params.season)
  AND b.rank IS NOT NULL
  AND coalesce(p.injury_status, 'ACTIVE') NOT IN ('OUT', 'INJURY_RESERVE', 'SUSPENSION')
  AND NOT EXISTS (SELECT 1 FROM core.rosters r WHERE r.season = b.season AND r.player_id = b.espn_player_id)
ORDER BY b.rank
LIMIT 10;
