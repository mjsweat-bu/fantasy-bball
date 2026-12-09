-- Game logs this season for a fantasy team's roster (dashboard recent-form charts).
-- One row per rostered player per NBA regular-season game he played (stats.nba.com via ref.player_xwalk).
-- FG% / FT%: sum makes and attempts over a window, then divide (the dashboard does this).
WITH params AS (
    SELECT 2027 AS season, 4 AS team_id
)
SELECT
    r.player_id, r.player_name, r.injury_status,
    g.game_date, g.team, g.opponent, g.is_home, g.result, g.minutes,
    g.pts, g.reb, g.ast, g.stl, g.blk, g.tov, g.fg3m, g.fgm, g.fga, g.ftm, g.fta
FROM core.rosters r
JOIN params ON params.season = r.season AND params.team_id = r.team_id
JOIN core.player_games g
  ON g.espn_player_id = r.player_id AND g.season = params.season AND g.season_type = 'Regular Season'
ORDER BY r.player_name, g.game_date;
