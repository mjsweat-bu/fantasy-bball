-- Every NBA player who has played this regular season, for the dashboard's player map: ids, name,
-- NBA team, ESPN position eligibility, current fantasy owner, and per-game lines over five windows.
-- One row per player per window (career, season, last15, last5, last3). League-wide, not per team.
--
-- career = every regular-season game in core.player_games (the data starts in 2021-22).
-- last N = his last N games this season (fewer if he has played fewer).
-- FG% / FT%: summed makes / summed attempts over the window, never an average of game percentages.
-- Owner: core.rosters (the latest league snapshot); no row there = free agent (fantasy_team_id null).
WITH params AS (
    SELECT 2027 AS season
),
games AS (
    SELECT g.*,
           row_number() OVER (PARTITION BY g.nba_player_id, g.season ORDER BY g.game_date DESC) AS recent_rank
    FROM core.player_games g
    WHERE g.season_type = 'Regular Season'
),
this_season AS (                                   -- who has played this season, and his latest game
    SELECT DISTINCT ON (g.nba_player_id)
           g.nba_player_id, g.espn_player_id, g.player_name, g.team AS last_game_team
    FROM games g
    JOIN params ON params.season = g.season
    ORDER BY g.nba_player_id, g.game_date DESC
),
windows (win, win_order, last_n, all_seasons) AS (
    VALUES ('career', 1, NULL::int, true), ('season', 2, NULL, false),
           ('last15', 3, 15, false), ('last5', 4, 5, false), ('last3', 5, 3, false)
),
lines AS (
    SELECT g.nba_player_id, w.win, w.win_order,
           count(*)                         AS gp,
           avg(g.minutes)                   AS min,
           avg(g.pts)  AS pts,  avg(g.reb)  AS reb,  avg(g.ast) AS ast, avg(g.fg3m) AS fg3m,
           avg(g.stl)  AS stl,  avg(g.blk)  AS blk,  avg(g.tov) AS tov,
           sum(g.fgm)::numeric / nullif(sum(g.fga), 0) AS fg_pct,
           sum(g.ftm)::numeric / nullif(sum(g.fta), 0) AS ft_pct
    FROM this_season s
    CROSS JOIN params
    CROSS JOIN windows w
    JOIN games g
      ON g.nba_player_id = s.nba_player_id
     AND (w.all_seasons OR g.season = params.season)
     AND (w.last_n IS NULL OR (g.season = params.season AND g.recent_rank <= w.last_n))
    GROUP BY g.nba_player_id, w.win, w.win_order
)
SELECT
    s.nba_player_id,
    s.espn_player_id,
    coalesce(p.player_name, s.player_name)                       AS player_name,
    -- ESPN's team is the current one (after trades); stats.nba.com abbreviations (PHI, PHX) throughout
    coalesce(core.nba_team_abbrev(nullif(p.pro_team, 'FA')), s.last_game_team) AS nba_team,
    array_to_string(ARRAY(SELECT pos FROM unnest(ARRAY['PG', 'SG', 'SF', 'PF', 'C']) pos
                          WHERE pos = ANY (p.eligible_positions)), ',') AS positions,
    r.team_id                                                    AS fantasy_team_id,
    (SELECT max(as_of) FROM core.rosters WHERE season = params.season) AS roster_as_of,
    l.win, l.gp, l.min, l.pts, l.reb, l.ast, l.fg3m, l.stl, l.blk, l.tov, l.fg_pct, l.ft_pct
FROM this_season s
CROSS JOIN params
JOIN lines l              ON l.nba_player_id = s.nba_player_id
LEFT JOIN core.players p  ON p.player_id = s.espn_player_id
LEFT JOIN core.rosters r  ON r.player_id = s.espn_player_id AND r.season = params.season
ORDER BY s.nba_player_id, l.win_order;
