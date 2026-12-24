-- The dashboard's Roster tab: every player with a real NBA game this season or a fantasy roster spot, with his season
-- and last-10-games lines. One row per ESPN player.
--
-- "Last 10" = the last 10 regular-season games he PLAYED (minutes > 0), however long ago: it always has a full sample,
-- but after an injury it can reach back weeks (l10_from says how far).
-- Owner, lineup slot, injury tag: the latest league snapshot (core.rosters; core.players for a free agent).
-- roster_status: ESPN's pool status in the newest daily snapshot (FREEAGENT, WAIVERS, ONTEAM), null if he isn't in it.
WITH params AS (
    SELECT 2027 AS season
),
games AS (
    SELECT g.*,
           row_number() OVER (PARTITION BY g.nba_player_id ORDER BY g.game_date DESC, g.game_id DESC) AS game_no
    FROM core.player_games g
    JOIN params ON params.season = g.season
    WHERE g.season_type = 'Regular Season' AND g.minutes > 0
),
form AS (
    SELECT
        nba_player_id,
        count(*)                                            AS gp,
        max(game_date)                                      AS last_game,
        count(*)       FILTER (WHERE game_no <= 10)         AS l10_gp,
        min(game_date) FILTER (WHERE game_no <= 10)         AS l10_from,
        avg(minutes)   AS minutes, avg(minutes) FILTER (WHERE game_no <= 10) AS l10_minutes,
        avg(pts)       AS pts,     avg(pts)     FILTER (WHERE game_no <= 10) AS l10_pts,
        avg(reb)       AS reb,     avg(reb)     FILTER (WHERE game_no <= 10) AS l10_reb,
        avg(ast)       AS ast,     avg(ast)     FILTER (WHERE game_no <= 10) AS l10_ast,
        avg(stl)       AS stl,     avg(stl)     FILTER (WHERE game_no <= 10) AS l10_stl,
        avg(blk)       AS blk,     avg(blk)     FILTER (WHERE game_no <= 10) AS l10_blk,
        avg(fg3m)      AS fg3m,    avg(fg3m)    FILTER (WHERE game_no <= 10) AS l10_fg3m,
        avg(tov)       AS tov,     avg(tov)     FILTER (WHERE game_no <= 10) AS l10_tov,
        avg(fgm)       AS fgm,     avg(fgm)     FILTER (WHERE game_no <= 10) AS l10_fgm,
        avg(fga)       AS fga,     avg(fga)     FILTER (WHERE game_no <= 10) AS l10_fga,
        avg(ftm)       AS ftm,     avg(ftm)     FILTER (WHERE game_no <= 10) AS l10_ftm,
        avg(fta)       AS fta,     avg(fta)     FILTER (WHERE game_no <= 10) AS l10_fta
    FROM games
    GROUP BY nba_player_id
),
pool AS (
    SELECT DISTINCT ON (i.espn_player_id) i.espn_player_id, i.roster_status
    FROM raw.espn_injury_daily i
    JOIN params ON params.season = i.season
    ORDER BY i.espn_player_id, i.snapshot_date DESC
)
SELECT
    p.player_id                                   AS espn_player_id,
    x.nba_player_id,
    p.player_name,
    core.nba_team_abbrev(nullif(p.pro_team, 'FA')) AS nba_team,
    array_to_string(ARRAY(SELECT pos FROM unnest(ARRAY['PG', 'SG', 'SF', 'PF', 'C']) pos
                          WHERE pos = ANY (p.eligible_positions)), ',') AS positions,
    r.team_id                                     AS fantasy_team_id,
    r.lineup_slot,
    coalesce(r.injury_status, p.injury_status)    AS injury_status,
    pool.roster_status,
    (SELECT max(as_of) FROM core.rosters WHERE season = params.season) AS roster_as_of,
    f.gp, f.last_game, f.l10_gp, f.l10_from, f.minutes, f.l10_minutes,
    f.pts, f.reb, f.ast, f.stl, f.blk, f.fg3m, f.tov, f.fgm, f.fga, f.ftm, f.fta,
    f.l10_pts, f.l10_reb, f.l10_ast, f.l10_stl, f.l10_blk, f.l10_fg3m, f.l10_tov, f.l10_fgm, f.l10_fga, f.l10_ftm, f.l10_fta
FROM core.players p
CROSS JOIN params
LEFT JOIN ref.player_xwalk x ON x.espn_player_id = p.player_id
LEFT JOIN core.rosters r     ON r.player_id = p.player_id AND r.season = params.season
LEFT JOIN form f             ON f.nba_player_id = x.nba_player_id
LEFT JOIN pool               ON pool.espn_player_id = p.player_id
WHERE r.player_id IS NOT NULL OR f.nba_player_id IS NOT NULL
ORDER BY p.player_id;
