-- ml.player_projections: per player x NBA game projections served to the lineup tools.
-- Written by `python -m fbb.ml.score` (run by `fbb.refresh` after the build, owner role); not rebuilt here:
-- this script only makes sure the schema and table exist. Each scoring run replaces the rows dated from its
-- as-of day on, so a past game keeps the last projection made on or before its date (the live comparison reads
-- those against core.player_games).
--   model_version: the fbb-projection registry version that was @champion ('3', ...) or 'v0' (the v0 bar,
--                  fbb.ml.baseline: the hand-set blend fit on NBA box scores), for the same rows.
--   Lines are per game given he plays; p_play is the chance he plays that game (injury tags not included).
CREATE SCHEMA IF NOT EXISTS ml;

CREATE TABLE IF NOT EXISTS ml.player_projections (
    nba_player_id   bigint      NOT NULL,
    game_date       date        NOT NULL,
    model_version   text        NOT NULL,
    espn_player_id  bigint,
    player_name     text,
    season          integer     NOT NULL,
    game_id         text        NOT NULL,          -- ESPN game id (core.team_schedule.espn_game_id)
    team            text        NOT NULL,          -- stats.nba.com abbreviations (PHI / PHX)
    opponent        text        NOT NULL,
    asof_date       date        NOT NULL,          -- box scores dated before this day were read
    scored_at       timestamptz NOT NULL,
    model_run_id    text,                          -- MLflow run of the model ('v0': none)
    p_play          double precision NOT NULL,
    minutes         double precision NOT NULL,
    minutes_p10     double precision,              -- quantiles given he plays (model only)
    minutes_p50     double precision,
    minutes_p90     double precision,
    pts             double precision NOT NULL,
    reb             double precision NOT NULL,
    ast             double precision NOT NULL,
    stl             double precision NOT NULL,
    blk             double precision NOT NULL,
    tov             double precision NOT NULL,
    fg3m            double precision NOT NULL,
    fgm             double precision NOT NULL,
    fga             double precision NOT NULL,
    ftm             double precision NOT NULL,
    fta             double precision NOT NULL,
    PRIMARY KEY (nba_player_id, game_date, model_version)
);

CREATE INDEX IF NOT EXISTS player_projections_date ON ml.player_projections (game_date, model_version);

-- the read-only roles read it like raw / core / ref (default privileges for later tables too); a role that
-- doesn't exist (local Docker) is skipped
DO $$
DECLARE r text;
BEGIN
    FOREACH r IN ARRAY ARRAY['analyst', 'fbb_reader'] LOOP
        IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = r) THEN
            EXECUTE format('GRANT USAGE ON SCHEMA ml TO %I', r);
            EXECUTE format('GRANT SELECT ON ALL TABLES IN SCHEMA ml TO %I', r);
            EXECUTE format('ALTER DEFAULT PRIVILEGES IN SCHEMA ml GRANT SELECT ON TABLES TO %I', r);
        END IF;
    END LOOP;
END $$;
