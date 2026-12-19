-- Served projections of finished game days (dashboard Model health panel, analysis/model_health.py).
-- One row per player x game day x model_version: the champion ('3', ...) and the v0 bar for the same rows.
-- "Finished" = dated before today (US Eastern); the actuals decide which of those days had box scores yet.
WITH params AS (
    SELECT 2027 AS season, '2026-12-19'::text AS today
)
SELECT p.nba_player_id, p.game_date, p.model_version, p.team, p.p_play, p.minutes,
       p.pts, p.reb, p.ast, p.stl, p.blk, p.tov, p.fg3m, p.fgm, p.fga, p.ftm, p.fta
FROM ml.player_projections p, params
WHERE p.season = params.season
  AND p.game_date < params.today::date;
