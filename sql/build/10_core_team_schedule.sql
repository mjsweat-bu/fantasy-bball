-- One row per NBA team per game: who they play, home or away, the fantasy week,
-- and rest between games. Every game appears twice, once from each team's side.
-- A postponed game stays in ESPN's schedule under its first date (the make-up game gets a new id):
-- `postponed` flags it, the rest columns skip it, and counts of games should filter on NOT postponed.
-- Reads core.player_games (09) for the postponed flag. Worked out in sql/analysis/matchups.sql.
-- Checks: python -m fbb.validate

DROP TABLE IF EXISTS core.team_schedule CASCADE;
CREATE TABLE core.team_schedule AS
WITH schedule AS (
    -- ESPN's pro schedule JSON, unnested in three steps:
    --   payload.settings.proTeams       array  -> one row per NBA team
    --   team.proGamesByScoringPeriod    object -> one row per (team, scoring period)
    --   ...[scoring period]             array  -> one row per game in that period
    SELECT
        s.season,
        (t ->> 'id')::int                AS pro_team_id,   -- whose schedule list this row came from
        (g ->> 'id')::bigint             AS espn_game_id,
        (g ->> 'scoringPeriodId')::int   AS scoring_period,
        (g ->> 'homeProTeamId')::int     AS home_team_id,
        (g ->> 'awayProTeamId')::int     AS away_team_id,
        -- epoch ms in UTC; convert to Eastern first, or late West-coast tips land on the next day
        (to_timestamp((g ->> 'date')::bigint / 1000.0) AT TIME ZONE 'America/New_York')::date AS game_date,
        (g ->> 'statsOfficial')::boolean AS stats_official  -- ESPN's stats are final; false until then
    FROM raw.espn_pro_schedule s
    CROSS JOIN LATERAL jsonb_array_elements(s.payload #> '{settings,proTeams}') t
    CROSS JOIN LATERAL jsonb_each(t -> 'proGamesByScoringPeriod') sp
    CROSS JOIN LATERAL jsonb_array_elements(sp.value) g
    WHERE (t ->> 'id')::int <> 0       -- id 0 is "FA" (free agents), not a team
      AND s.season >= 2022             -- NBA game logs start in 2021-22; 2021 also has a
                                       -- ghost postponed game (CHA, 2021-02-07, listed twice)
),
boxed AS (
    -- team-days with a box score (core.player_games: stats.nba.com or the ESPN fallback; PHI / PHX)
    SELECT DISTINCT game_date, team FROM core.player_games
),
team_schedules AS (
    SELECT
        s.season,
        s.espn_game_id,
        s.pro_team_id,
        tm.abbrev                                        AS team,
        CASE WHEN s.pro_team_id = s.home_team_id
             THEN s.away_team_id ELSE s.home_team_id END AS opponent_pro_team_id,
        opp.abbrev                                       AS opponent,
        s.pro_team_id = s.home_team_id                   AS is_home,
        s.game_date,
        to_char(s.game_date, 'Dy')                       AS day_of_week,
        s.scoring_period,                                -- ESPN fantasy day; joins to core.player_days
        m.matchup_period,                                -- fantasy week; null outside the fantasy season
        -- Postponed: the game's day is over, ESPN never made its stats official, and neither team has a box
        -- score that day. A day is over at 6 AM Eastern the next morning, after late West Coast games and
        -- overtimes, so a run just after midnight doesn't flag a game still being played. 2022-2026: 23 games
        -- (11 of them COVID, Dec 2021); the one unofficial game that was played (401810087) has box scores.
        s.game_date < ((now() AT TIME ZONE 'America/New_York') - interval '6 hours')::date
            AND s.stats_official IS NOT TRUE
            AND b.team IS NULL AND bo.team IS NULL       AS postponed
    FROM schedule s
    LEFT JOIN ref.pro_teams tm  ON tm.pro_team_id = s.pro_team_id
    LEFT JOIN ref.pro_teams opp ON opp.pro_team_id =
        CASE WHEN s.pro_team_id = s.home_team_id THEN s.away_team_id ELSE s.home_team_id END
    LEFT JOIN raw.espn_matchup_days m ON m.season = s.season AND m.scoring_period = s.scoring_period
    LEFT JOIN boxed b  ON b.game_date = s.game_date AND b.team = core.nba_team_abbrev(tm.abbrev)
    LEFT JOIN boxed bo ON bo.game_date = s.game_date AND bo.team = core.nba_team_abbrev(opp.abbrev)
),
rest AS (
    -- Rest between the games that are played: a postponed game left in would make the team's next game a
    -- fake back-to-back. Postponed rows get no rest columns.
    SELECT
        espn_game_id,
        pro_team_id,
        -- previous game in the same season (null on opening night)
        lag(game_date) OVER (PARTITION BY season, pro_team_id ORDER BY game_date) AS prev_game_date,
        -- previous game in any season (opening night gets last season's final game)
        lag(game_date) OVER (PARTITION BY pro_team_id ORDER BY game_date)         AS prev_game_date_any_season
    FROM team_schedules
    WHERE NOT postponed
)
SELECT
    t.*,
    r.prev_game_date,
    r.prev_game_date_any_season,
    t.game_date - r.prev_game_date                       AS days_since_last_game,  -- 1 = back-to-back; null on opening night
    coalesce(t.game_date - r.prev_game_date = 1, false)  AS is_back_to_back
FROM team_schedules t
LEFT JOIN rest r USING (espn_game_id, pro_team_id);

ALTER TABLE core.team_schedule ADD PRIMARY KEY (espn_game_id, pro_team_id);
ALTER TABLE core.team_schedule ADD UNIQUE (pro_team_id, game_date);
CREATE INDEX ON core.team_schedule (season, scoring_period);
