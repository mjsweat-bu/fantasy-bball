-- Every NBA player's per-game line this regular season (stats.nba.com game logs), for the
-- dashboard's z-score pool. Same columns as trade_eval.load_player_seasons(), so
-- trade_eval.zscore_season() runs on it unchanged.
WITH params AS (
    SELECT 2027 AS season
)
SELECT
    g.nba_player_id                 AS "PLAYER_ID",
    max(g.player_name)              AS "PLAYER_NAME",
    max(g.espn_player_id)           AS espn_player_id,
    count(*)                        AS "GP",
    avg(g.minutes)                  AS "MIN",
    avg(g.pts)  AS "PTS",  avg(g.reb)  AS "REB",  avg(g.ast) AS "AST", avg(g.stl) AS "STL",
    avg(g.blk)  AS "BLK",  avg(g.fg3m) AS "FG3M", avg(g.tov) AS "TOV",
    avg(g.fgm)  AS "FGM",  avg(g.fga)  AS "FGA",  avg(g.ftm) AS "FTM", avg(g.fta) AS "FTA"
FROM core.player_games g
JOIN params ON params.season = g.season
WHERE g.season_type = 'Regular Season'
GROUP BY g.nba_player_id;
