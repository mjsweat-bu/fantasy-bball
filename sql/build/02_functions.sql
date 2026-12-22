-- Helpers used by the core build scripts.

-- ESPN keys stats by numeric id ({"0": 21, "6": 9, ...}). Rename the keys to stat
-- names ({"PTS": 21, "REB": 9, ...}) using ref.stats; unknown ids keep their number.
CREATE OR REPLACE FUNCTION core.stat_names(stats jsonb) RETURNS jsonb
LANGUAGE sql STABLE AS $$
    SELECT coalesce(jsonb_object_agg(coalesce(s.stat_name, e.key), e.value), '{}'::jsonb)
    FROM jsonb_each(coalesce(stats, '{}'::jsonb)) e
    LEFT JOIN ref.stats s ON s.stat_id = e.key
$$;

-- ESPN timestamps are epoch milliseconds.
CREATE OR REPLACE FUNCTION core.from_epoch_ms(ms bigint) RETURNS timestamptz
LANGUAGE sql IMMUTABLE AS $$
    SELECT CASE WHEN ms IS NULL OR ms = 0 THEN NULL ELSE to_timestamp(ms / 1000.0) END
$$;

-- ESPN box-score cells are strings ('38', '+5', '7-13'). An integer, or null for anything else
-- ('--', '', null), so one odd cell can't fail a build; fbb.validate flags the nulls.
CREATE OR REPLACE FUNCTION core.int_or_null(t text) RETURNS integer
LANGUAGE sql IMMUTABLE AS $$
    SELECT CASE WHEN btrim(t) ~ '^[+-]?[0-9]+$' THEN btrim(t)::integer END
$$;

-- Sportsbook prices in ESPN's odds JSON are 'american' strings: '-4.5', '+160', '235.5'.
-- As numbers; 'EVEN' = +100, 'PK' (pick'em spread) = 0; anything else ('OFF', null) = null.
CREATE OR REPLACE FUNCTION core.american_num(t text) RETURNS numeric
LANGUAGE sql IMMUTABLE AS $$
    SELECT CASE
        WHEN upper(btrim(t)) IN ('EVEN', 'EV') THEN 100
        WHEN upper(btrim(t)) IN ('PK', 'PICK') THEN 0
        WHEN btrim(t) ~ '^[+-]?[0-9]+(\.[0-9]+)?$' THEN btrim(t)::numeric
    END
$$;
