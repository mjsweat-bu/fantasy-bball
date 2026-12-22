-- Every player the dashboard's Trade page can show: everyone on a fantasy roster, plus every free agent
-- who has played this regular season (to fill an open roster spot). One row per ESPN player.
--
-- Owner and injury tag: core.rosters (the latest league snapshot); no row there = free agent
-- (fantasy_team_id null, injury tag from core.players). NBA id: ref.player_xwalk.
-- espn_rating: ESPN's player rater for the season so far (raw.espn_players ratings -> '0' -> totalRating),
-- the number managers see when they judge a trade.
-- adp: ESPN average draft position, what managers paid for him (undrafted players sit at about 140);
-- pct_owned: percent of ESPN leagues that roster him. Both from core.player_seasons.
WITH params AS (
    SELECT 2027 AS season
),
played AS (
    SELECT DISTINCT g.nba_player_id
    FROM core.player_games g
    JOIN params ON params.season = g.season
    WHERE g.season_type = 'Regular Season'
),
rater AS (
    SELECT DISTINCT ON (e.player_id)
           e.player_id, (e.payload -> 'ratings' -> '0' ->> 'totalRating')::float AS espn_rating
    FROM raw.espn_players e
    JOIN params ON params.season = e.season
    ORDER BY e.player_id, e.fetched_at DESC
)
SELECT
    p.player_id                                                   AS espn_player_id,
    x.nba_player_id,
    p.player_name,
    core.nba_team_abbrev(nullif(p.pro_team, 'FA'))                AS nba_team,
    array_to_string(ARRAY(SELECT pos FROM unnest(ARRAY['PG', 'SG', 'SF', 'PF', 'C']) pos
                          WHERE pos = ANY (p.eligible_positions)), ',') AS positions,
    r.team_id                                                     AS fantasy_team_id,
    coalesce(r.injury_status, p.injury_status)                    AS injury_status,
    rt.espn_rating,
    ps.adp,
    ps.pct_owned,
    (SELECT max(as_of) FROM core.rosters WHERE season = params.season) AS roster_as_of
FROM core.players p
CROSS JOIN params
LEFT JOIN ref.player_xwalk x ON x.espn_player_id = p.player_id
LEFT JOIN core.rosters r     ON r.player_id = p.player_id AND r.season = params.season
LEFT JOIN rater rt           ON rt.player_id = p.player_id
LEFT JOIN core.player_seasons ps ON ps.player_id = p.player_id AND ps.season = params.season
WHERE r.player_id IS NOT NULL
   OR x.nba_player_id IN (SELECT nba_player_id FROM played)
ORDER BY p.player_id;
