-- Box scores to score the served projections against (dashboard Model health panel), as fbb.ml.score.run_compare
-- reads them: regular-season core.player_games rows from `since` up to yesterday (US Eastern).
WITH params AS (
    SELECT '2026-12-19'::text AS since, '2026-12-19'::text AS today
)
SELECT g.nba_player_id, g.team, g.game_date, g.minutes,
       g.pts, g.reb, g.ast, g.stl, g.blk, g.tov, g.fg3m, g.fgm, g.fga, g.ftm, g.fta
FROM core.player_games g, params
WHERE g.season_type = 'Regular Season'
  AND g.game_date >= params.since::date
  AND g.game_date < params.today::date;
