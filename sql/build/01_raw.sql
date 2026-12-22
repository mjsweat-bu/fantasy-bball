-- Raw ESPN API responses, stored as returned. Loaded by src/fbb/ingest.py;
-- everything in core.* is rebuilt from these tables by the later build scripts.
-- The loader also runs this file first, so the tables exist before the first load.
CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS ref;
CREATE SCHEMA IF NOT EXISTS core;

-- One row per season per league request:
--   league -> views mTeam, mRoster, mMatchup, mSettings, mStandings
--             (teams, owners, end-of-load rosters, full schedule, settings, status)
--   draft  -> view mDraftDetail
CREATE TABLE IF NOT EXISTS raw.espn_league (
    season      integer NOT NULL,
    kind        text    NOT NULL,
    payload     jsonb   NOT NULL,
    fetched_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (season, kind)
);

-- Box scores for one scoring period (one day in basketball): views mMatchupScore +
-- mScoreboard filtered to that day's matchup period. Each matchup's
-- home/away.rosterForCurrentScoringPeriod holds every rostered player's lineup slot
-- and stat line for that day.
CREATE TABLE IF NOT EXISTS raw.espn_scoring_periods (
    season          integer NOT NULL,
    scoring_period  integer NOT NULL,
    matchup_period  integer NOT NULL,
    payload         jsonb   NOT NULL,
    fetched_at      timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (season, scoring_period)
);

-- Which matchup period (fantasy week) each scoring period (day) belongs to, for the
-- whole season including days not played yet. Week boundaries are irregular (short
-- opening week, long All-Star week, two-week playoff rounds), so this comes from
-- ESPN rather than a calendar rule. matchup_period is null for past days with no
-- fantasy games. Filled by ingest.load_matchup_days.
CREATE TABLE IF NOT EXISTS raw.espn_matchup_days (
    season          integer NOT NULL,
    scoring_period  integer NOT NULL,
    matchup_period  integer,
    fetched_at      timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (season, scoring_period)
);

-- Transactions (adds, drops, waivers, trades, lineup moves) per scoring period: view mTransactions2.
CREATE TABLE IF NOT EXISTS raw.espn_transactions (
    season          integer NOT NULL,
    scoring_period  integer NOT NULL,
    payload         jsonb   NOT NULL,
    fetched_at      timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (season, scoring_period)
);

-- Player pool for a season (view kona_player_info): one row per player with
-- ownership, ratings and stat splits (season totals, last 7/15/30, projections).
CREATE TABLE IF NOT EXISTS raw.espn_players (
    season      integer NOT NULL,
    player_id   integer NOT NULL,
    payload     jsonb   NOT NULL,
    fetched_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (season, player_id)
);

-- Daily history of ESPN injury tags, one row per player in the pool per day (rostered
-- and free agents). Append-only: ESPN only returns today's tag, so this table is the
-- only record of past ones. Written by src/fbb/ingest_injuries.py on every load of the
-- current season (and python -m fbb.ingest_injuries). snapshot_date is the US Eastern
-- date of the capture; several captures in a day merge into one row: the latest one
-- fills the row, first_captured_at / first_injury_status keep the earliest.
CREATE TABLE IF NOT EXISTS raw.espn_injury_daily (
    snapshot_date        date        NOT NULL,
    espn_player_id       integer     NOT NULL,
    season               integer     NOT NULL,
    captured_at          timestamptz NOT NULL,   -- latest capture that day; the columns below are from it
    player_name          text,
    pro_team_id          integer,
    pro_team             text,                   -- ESPN abbreviation (PHL / PHO); FA = no NBA team
    injury_status        text,                   -- ACTIVE, DAY_TO_DAY, OUT, SUSPENSION; null = ESPN gave none
    injured              boolean,
    active               boolean,
    roster_status        text,                   -- ONTEAM, FREEAGENT, WAIVERS
    on_team_id           integer,                -- fantasy team; 0 = not rostered
    percent_owned        numeric,
    percent_started      numeric,
    last_news_at         timestamptz,            -- ESPN's latest news item on the player
    source               text        NOT NULL,   -- player_pool (live) | box_scores (backfill, rostered only)
    first_captured_at    timestamptz NOT NULL,   -- earliest capture that day
    first_injury_status  text,                   -- the tag at first_captured_at
    PRIMARY KEY (snapshot_date, espn_player_id)
);
CREATE INDEX IF NOT EXISTS espn_injury_daily_player ON raw.espn_injury_daily (espn_player_id, snapshot_date);

-- NBA schedule for a season (view proTeamSchedules_wl).
CREATE TABLE IF NOT EXISTS raw.espn_pro_schedule (
    season      integer PRIMARY KEY,
    payload     jsonb   NOT NULL,
    fetched_at  timestamptz NOT NULL DEFAULT now()
);

-- NBA player game logs from stats.nba.com (nba_api LeagueGameLog), one row per
-- player per game, loaded by src/fbb/ingest_nba.py. season is the ESPN-style end
-- year (2026-27 -> 2027); season_type is the type the rows were requested as
-- (Regular Season, PlayIn, Playoffs). payload is the row as {header: value}.
CREATE TABLE IF NOT EXISTS raw.nba_game_logs (
    game_id         text    NOT NULL,
    nba_player_id   integer NOT NULL,
    season          integer NOT NULL,
    season_type     text    NOT NULL,
    payload         jsonb   NOT NULL,
    fetched_at      timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (game_id, nba_player_id)
);
CREATE INDEX IF NOT EXISTS nba_game_logs_season ON raw.nba_game_logs (season, season_type);

-- Betting lines for NBA games from ESPN's core API (DraftKings; ESPN BET for 2024-25)
-- (sports.core.api.espn.com/.../events/{id}/competitions/{id}/odds), one row per game,
-- loaded by src/fbb/ingest_odds.py. espn_game_id = core.team_schedule.espn_game_id.
-- payload is the provider item named exactly as the season's book (ingest_odds.BOOKS), slimmed to save space ($ref,
-- links, logos, propBets dropped; price objects keep only 'american'; team = {id}).
-- payload is null when ESPN had no line from that book, so the backfill doesn't ask again.
CREATE TABLE IF NOT EXISTS raw.espn_game_odds (
    espn_game_id    bigint  PRIMARY KEY,
    season          integer NOT NULL,
    payload         jsonb,                   -- null = no line from the season's book when fetched
    fetched_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS espn_game_odds_season ON raw.espn_game_odds (season);

-- NBA box scores from ESPN's site API (site.api.espn.com/.../nba/summary?event={id}), one row per
-- finished game, loaded by src/fbb/ingest_espn_box.py: the fallback for games raw.nba_game_logs
-- doesn't have yet (stats.nba.com refuses GitHub's runners). espn_game_id = core.team_schedule.espn_game_id;
-- game_date is the Eastern date from the schedule. payload is the summary slimmed to the header and
-- box score (ingest_espn_box.slim): each athlete's stats are an object keyed by ESPN's column names.
CREATE TABLE IF NOT EXISTS raw.espn_box_scores (
    espn_game_id    bigint  PRIMARY KEY,
    season          integer NOT NULL,
    game_date       date    NOT NULL,
    payload         jsonb   NOT NULL,
    fetched_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS espn_box_scores_season ON raw.espn_box_scores (season, game_date);

-- Accent stripping for name matching in the player crosswalk (Jokić -> Jokic).
CREATE EXTENSION IF NOT EXISTS unaccent;

-- Lookups, refilled by the loader from espn_api.basketball.constant
CREATE TABLE IF NOT EXISTS ref.stats (
    stat_id     text PRIMARY KEY,   -- ESPN stat id as it appears in JSON keys ("0", "1", ...)
    stat_name   text NOT NULL       -- PTS, BLK, FGM, ...
);
CREATE TABLE IF NOT EXISTS ref.lineup_slots (
    slot_id     integer PRIMARY KEY,
    slot_name   text NOT NULL       -- PG, SG, G, UT, BE, IR, ...
);
CREATE TABLE IF NOT EXISTS ref.pro_teams (
    pro_team_id integer PRIMARY KEY,
    abbrev      text NOT NULL
);
CREATE TABLE IF NOT EXISTS ref.stat_splits (
    split_prefix text PRIMARY KEY,  -- first two chars of a stat split id ("00", "10", ...)
    split_name   text NOT NULL      -- total, projected, last_7, ...
);
