-- One row per NBA player per game, with the matching ESPN player id and ESPN scoring period so it
-- joins to core.player_days and your league's weeks. stats.nba.com (raw.nba_game_logs) is the source;
-- a game it hasn't delivered yet comes from ESPN's box score (raw.espn_box_scores, core.espn_box_scores)
-- until it does (source = 'espn'). See docs/data_contracts.md.

-- ESPN scoring period (one per day) for each NBA game date, from ESPN's pro schedule.
-- Dates are Eastern, the NBA's schedule time zone.
DROP TABLE IF EXISTS ref.espn_scoring_dates CASCADE;
CREATE TABLE ref.espn_scoring_dates AS
SELECT DISTINCT
    s.season,
    (to_timestamp((g ->> 'date')::bigint / 1000.0) AT TIME ZONE 'America/New_York')::date AS game_date,
    (g ->> 'scoringPeriodId')::int                                                          AS scoring_period
FROM raw.espn_pro_schedule s
CROSS JOIN LATERAL jsonb_array_elements(s.payload #> '{settings,proTeams}') t
CROSS JOIN LATERAL jsonb_each(t -> 'proGamesByScoringPeriod') sp
CROSS JOIN LATERAL jsonb_array_elements(sp.value) g;
ALTER TABLE ref.espn_scoring_dates ADD PRIMARY KEY (season, game_date);

-- ESPN box scores (raw.espn_box_scores, the stats.nba.com fallback), one row per ESPN game per player
-- who played (didNotPlay false), in core.player_games' columns: NBA abbreviations (PHI / PHX), whole
-- minutes, nba_player_id from ref.player_xwalk (null = no stats.nba.com history to map to yet).
-- Every fetched game is here, including ones stats.nba.com also has (in_nba_logs): fbb.validate
-- compares the two sources on those.
DROP TABLE IF EXISTS core.espn_box_scores CASCADE;
CREATE TABLE core.espn_box_scores AS
WITH sides AS (                                  -- the two competitors of each game
    SELECT b.season, b.espn_game_id, b.game_date, b.payload AS g,
           (c #>> '{team,id}')::int        AS pro_team_id,
           c ->> 'homeAway' = 'home'       AS is_home,
           (c ->> 'winner')::boolean       AS winner
    FROM raw.espn_box_scores b
    CROSS JOIN LATERAL jsonb_array_elements(b.payload -> 'competitors') c
),
logged AS (                                      -- games stats.nba.com has, by date and team
    SELECT DISTINCT season, (payload ->> 'GAME_DATE')::date AS game_date, payload ->> 'TEAM_ABBREVIATION' AS team
    FROM raw.nba_game_logs
),
games AS (
    SELECT h.season, h.espn_game_id, h.game_date, h.g, h.winner AS home_won,
           h.pro_team_id AS home_id, a.pro_team_id AS away_id,
           core.nba_team_abbrev(ht.abbrev) AS home, core.nba_team_abbrev(at.abbrev) AS away,
           l.team IS NOT NULL              AS in_nba_logs
    FROM sides h
    JOIN sides a ON a.espn_game_id = h.espn_game_id AND NOT a.is_home
    JOIN ref.pro_teams ht ON ht.pro_team_id = h.pro_team_id
    JOIN ref.pro_teams at ON at.pro_team_id = a.pro_team_id
    LEFT JOIN logged l ON l.season = h.season AND l.game_date = h.game_date
                      AND l.team = core.nba_team_abbrev(ht.abbrev)
    WHERE h.is_home
),
players AS (
    SELECT gm.*, (side #>> '{team,id}')::int = gm.home_id AS is_home, a
    FROM games gm
    CROSS JOIN LATERAL jsonb_array_elements(gm.g -> 'players') side
    CROSS JOIN LATERAL jsonb_array_elements(side -> 'athletes') a
    WHERE NOT coalesce((a ->> 'didNotPlay')::boolean, false) AND a -> 'stats' <> '{}'::jsonb
)
SELECT
    p.season,
    CASE (p.g #>> '{season,type}')::int WHEN 2 THEN 'Regular Season' WHEN 3 THEN 'Playoffs'
                                        WHEN 5 THEN 'Play-In' END        AS season_type,
    p.espn_game_id,
    p.game_date,
    sd.scoring_period,
    (p.a #>> '{athlete,id}')::int                                        AS espn_player_id,
    x.nba_player_id,
    p.a #>> '{athlete,displayName}'                                      AS player_name,
    CASE WHEN p.is_home THEN p.home ELSE p.away END                      AS team,
    CASE WHEN p.is_home THEN p.away ELSE p.home END                      AS opponent,
    p.is_home,
    CASE WHEN p.is_home = p.home_won THEN 'W' ELSE 'L' END               AS result,
    core.int_or_null(p.a #>> '{stats,MIN}')                              AS minutes,
    core.int_or_null(p.a #>> '{stats,PTS}')                              AS pts,
    core.int_or_null(p.a #>> '{stats,REB}')                              AS reb,
    core.int_or_null(p.a #>> '{stats,OREB}')                             AS oreb,
    core.int_or_null(p.a #>> '{stats,DREB}')                             AS dreb,
    core.int_or_null(p.a #>> '{stats,AST}')                              AS ast,
    core.int_or_null(p.a #>> '{stats,STL}')                              AS stl,
    core.int_or_null(p.a #>> '{stats,BLK}')                              AS blk,
    core.int_or_null(p.a #>> '{stats,TO}')                               AS tov,
    core.int_or_null(split_part(p.a #>> '{stats,3PT}', '-', 1))          AS fg3m,
    core.int_or_null(split_part(p.a #>> '{stats,3PT}', '-', 2))          AS fg3a,
    core.int_or_null(split_part(p.a #>> '{stats,FG}', '-', 1))           AS fgm,
    core.int_or_null(split_part(p.a #>> '{stats,FG}', '-', 2))           AS fga,
    core.int_or_null(split_part(p.a #>> '{stats,FT}', '-', 1))           AS ftm,
    core.int_or_null(split_part(p.a #>> '{stats,FT}', '-', 2))           AS fta,
    core.int_or_null(p.a #>> '{stats,PF}')                               AS pf,
    core.int_or_null(p.a #>> '{stats,+/-}')                              AS plus_minus,
    p.in_nba_logs                                                        -- stats.nba.com has this game
FROM players p
LEFT JOIN (SELECT espn_player_id, min(nba_player_id) AS nba_player_id    -- only ESPN ids matched to one NBA id
           FROM ref.player_xwalk WHERE espn_player_id IS NOT NULL
           GROUP BY espn_player_id HAVING count(*) = 1) x ON x.espn_player_id = (p.a #>> '{athlete,id}')::int
LEFT JOIN ref.espn_scoring_dates sd ON sd.season = p.season AND sd.game_date = p.game_date;
ALTER TABLE core.espn_box_scores ADD PRIMARY KEY (espn_game_id, espn_player_id);

DROP TABLE IF EXISTS core.player_games CASCADE;
CREATE TABLE core.player_games AS
WITH nba_name AS (                               -- each player's latest stats.nba.com name, for ESPN rows
    SELECT DISTINCT ON (nba_player_id) nba_player_id, payload ->> 'PLAYER_NAME' AS player_name
    FROM raw.nba_game_logs
    ORDER BY nba_player_id, (payload ->> 'GAME_DATE')::date DESC
)
SELECT
    g.season,
    CASE g.season_type WHEN 'PlayIn' THEN 'Play-In' ELSE g.season_type END AS season_type,  -- Regular Season, Play-In, Playoffs
    g.game_id,
    (p ->> 'GAME_DATE')::date                  AS game_date,
    sd.scoring_period,                          -- null outside ESPN's fantasy calendar (e.g. playoffs)
    g.nba_player_id,
    x.espn_player_id,                           -- null until matched (see core.xwalk_unmatched)
    p ->> 'PLAYER_NAME'                        AS player_name,
    p ->> 'TEAM_ABBREVIATION'                  AS team,
    right(p ->> 'MATCHUP', 3)                  AS opponent,
    p ->> 'MATCHUP' LIKE '%vs.%'               AS is_home,
    p ->> 'WL'                                 AS result,
    (p ->> 'MIN')::numeric                     AS minutes,
    (p ->> 'PTS')::int                         AS pts,
    (p ->> 'REB')::int                         AS reb,
    (p ->> 'OREB')::int                        AS oreb,
    (p ->> 'DREB')::int                        AS dreb,
    (p ->> 'AST')::int                         AS ast,
    (p ->> 'STL')::int                         AS stl,
    (p ->> 'BLK')::int                         AS blk,
    (p ->> 'TOV')::int                         AS tov,
    (p ->> 'FG3M')::int                        AS fg3m,
    (p ->> 'FG3A')::int                        AS fg3a,
    (p ->> 'FGM')::int                         AS fgm,
    (p ->> 'FGA')::int                         AS fga,
    (p ->> 'FTM')::int                         AS ftm,
    (p ->> 'FTA')::int                         AS fta,
    (p ->> 'PF')::int                          AS pf,
    (p ->> 'PLUS_MINUS')::int                  AS plus_minus,
    'stats.nba.com'                            AS source      -- or 'espn' (fallback rows below)
FROM raw.nba_game_logs g
CROSS JOIN LATERAL (SELECT g.payload AS p) j
LEFT JOIN ref.player_xwalk x       ON x.nba_player_id = g.nba_player_id
LEFT JOIN ref.espn_scoring_dates sd ON sd.season = g.season AND sd.game_date = (p ->> 'GAME_DATE')::date
UNION ALL
-- ESPN fallback: games stats.nba.com hasn't delivered, for players mapped to an NBA id. game_id is
-- the ESPN game id as text ('401910151'; stats.nba.com ids start with '00'); the name is the one
-- stats.nba.com last used, so a player's rows read the same across sources.
SELECT
    e.season, e.season_type, e.espn_game_id::text, e.game_date, e.scoring_period, e.nba_player_id,
    e.espn_player_id, coalesce(n.player_name, e.player_name), e.team, e.opponent, e.is_home, e.result,
    e.minutes::numeric, e.pts, e.reb, e.oreb, e.dreb, e.ast, e.stl, e.blk, e.tov, e.fg3m, e.fg3a,
    e.fgm, e.fga, e.ftm, e.fta, e.pf, e.plus_minus, 'espn'
FROM core.espn_box_scores e
LEFT JOIN nba_name n ON n.nba_player_id = e.nba_player_id
WHERE NOT e.in_nba_logs AND e.nba_player_id IS NOT NULL;
ALTER TABLE core.player_games ADD PRIMARY KEY (game_id, nba_player_id);
CREATE INDEX ON core.player_games (espn_player_id, game_date);
CREATE INDEX ON core.player_games (season, season_type);
