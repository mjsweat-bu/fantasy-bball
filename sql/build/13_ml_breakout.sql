-- ml.breakout_alerts: one row per free agent scored x day, the chance his role grows over the next 28 days.
-- Written by `python -m fbb.ml.breakout` (run by `fbb.refresh` after the projections, owner role); not rebuilt here:
-- this script only makes sure the table exists. A run replaces its own day and keeps the earlier ones, which are
-- graded once their 28 days are over.
CREATE SCHEMA IF NOT EXISTS ml;

CREATE TABLE IF NOT EXISTS ml.breakout_alerts (
    asof_date       date        NOT NULL,          -- box scores dated before this day were read
    nba_player_id   bigint      NOT NULL,
    espn_player_id  bigint      NOT NULL,
    player_name     text        NOT NULL,
    team            text        NOT NULL,          -- stats.nba.com abbreviation (PHI / PHX) of his last game
    season          integer     NOT NULL,
    rank            integer,                       -- 1 = best chance; null = can't play (OUT, IR, suspended)
    chance          double precision NOT NULL,
    l5_z            double precision NOT NULL,     -- per-game 9-category value, last 5 games / season,
    td_z            double precision NOT NULL,     --   on last season's scale
    l5_minutes      double precision NOT NULL,
    td_minutes      double precision NOT NULL,
    n_td            integer     NOT NULL,          -- games played this season
    injury_status   text,
    teammates_out   text,                          -- who is out and was playing 20+ minutes (context, not an input)
    model_version   text        NOT NULL,
    scored_at       timestamptz NOT NULL,
    PRIMARY KEY (asof_date, nba_player_id)
);

DO $$
DECLARE r text;
BEGIN
    FOREACH r IN ARRAY ARRAY['analyst', 'fbb_reader'] LOOP
        IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = r) THEN
            EXECUTE format('GRANT USAGE ON SCHEMA ml TO %I', r);
            EXECUTE format('GRANT SELECT ON ml.breakout_alerts TO %I', r);
        END IF;
    END LOOP;
END $$;
