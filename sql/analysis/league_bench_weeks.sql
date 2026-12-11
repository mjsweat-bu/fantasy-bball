-- League page (dashboard /api/league): one season's finished category weeks, each scored again with
-- the bench players who played on days a starter didn't (the method of bench_losses.sql: open
-- slots are filled best first by PTS+REB+AST+3PM+STL+BLK-TO; positions are ignored, so a few swaps
-- may not have been legal). One row per team per matchup; a week "lost to the bench" is
-- result = 'L' with wins_with_bench > losses_with_bench.
-- Filtered to one season throughout so it stays cheap (~1 s); the page runs it once per season.
WITH params AS (
    SELECT 2027 AS season
),
days AS (
    SELECT pd.*,
           count(*) FILTER (WHERE pd.is_starter AND NOT pd.played)
               OVER (PARTITION BY pd.scoring_period, pd.team_id) AS open_slots
    FROM core.player_days pd
    JOIN params p ON pd.season = p.season
),
bench AS (
    SELECT d.*,
           row_number() OVER (
               PARTITION BY d.scoring_period, d.team_id
               ORDER BY (coalesce((d.stats->>'PTS')::numeric, 0) + coalesce((d.stats->>'REB')::numeric, 0)
                       + coalesce((d.stats->>'AST')::numeric, 0) + coalesce((d.stats->>'3PM')::numeric, 0)
                       + coalesce((d.stats->>'STL')::numeric, 0) + coalesce((d.stats->>'BLK')::numeric, 0)
                       - coalesce((d.stats->>'TO')::numeric, 0)) DESC,
                        d.player_id) AS rk        -- ties at the cutoff: lowest player id, so runs agree
    FROM days d
    WHERE d.lineup_slot = 'BE' AND d.played AND d.open_slots > 0
),
added AS (       -- stats the team left on the bench, per team per matchup
    SELECT matchup_id, team_id,
           count(*)                                       AS games_left_on_bench,
           sum(coalesce((stats->>'PTS')::numeric, 0))     AS pts,
           sum(coalesce((stats->>'REB')::numeric, 0))     AS reb,
           sum(coalesce((stats->>'AST')::numeric, 0))     AS ast,
           sum(coalesce((stats->>'3PM')::numeric, 0))     AS tpm,
           sum(coalesce((stats->>'STL')::numeric, 0))     AS stl,
           sum(coalesce((stats->>'BLK')::numeric, 0))     AS blk,
           sum(coalesce((stats->>'TO')::numeric, 0))      AS tov,
           sum(coalesce((stats->>'FGM')::numeric, 0))     AS fgm,
           sum(coalesce((stats->>'FGA')::numeric, 0))     AS fga,
           sum(coalesce((stats->>'FTM')::numeric, 0))     AS ftm,
           sum(coalesce((stats->>'FTA')::numeric, 0))     AS fta
    FROM bench
    WHERE rk <= open_slots
    GROUP BY matchup_id, team_id
),
totals AS (      -- actual weekly totals, one row per team per matchup
    SELECT c.matchup_id, c.team_id,
           max(c.value) FILTER (WHERE c.stat_name = 'PTS') AS pts,
           max(c.value) FILTER (WHERE c.stat_name = 'REB') AS reb,
           max(c.value) FILTER (WHERE c.stat_name = 'AST') AS ast,
           max(c.value) FILTER (WHERE c.stat_name = '3PM') AS tpm,
           max(c.value) FILTER (WHERE c.stat_name = 'STL') AS stl,
           max(c.value) FILTER (WHERE c.stat_name = 'BLK') AS blk,
           max(c.value) FILTER (WHERE c.stat_name = 'TO')  AS tov,
           max(c.value) FILTER (WHERE c.stat_name = 'FGM') AS fgm,
           max(c.value) FILTER (WHERE c.stat_name = 'FGA') AS fga,
           max(c.value) FILTER (WHERE c.stat_name = 'FTM') AS ftm,
           max(c.value) FILTER (WHERE c.stat_name = 'FTA') AS fta
    FROM core.matchup_categories c
    JOIN params p ON c.season = p.season
    GROUP BY c.matchup_id, c.team_id
)
SELECT tm.season, tm.matchup_id, tm.matchup_period, tm.team_id, tm.opponent_id, tm.result,
       coalesce(a.games_left_on_bench, 0) AS games_left_on_bench,
       c.wins   AS wins_with_bench,
       c.losses AS losses_with_bench
FROM core.team_matchups tm
JOIN params p       ON tm.season = p.season
JOIN core.seasons s ON s.season = tm.season
JOIN totals me      ON me.matchup_id = tm.matchup_id AND me.team_id = tm.team_id
JOIN totals opp     ON opp.matchup_id = tm.matchup_id AND opp.team_id = tm.opponent_id
LEFT JOIN added a   ON a.matchup_id = tm.matchup_id AND a.team_id = tm.team_id
CROSS JOIN LATERAL (
    -- the 9 categories again, with the bench stats added (higher is better except TO)
    SELECT count(*) FILTER (WHERE (mine > theirs AND NOT low) OR (mine < theirs AND low)) AS wins,
           count(*) FILTER (WHERE (mine < theirs AND NOT low) OR (mine > theirs AND low)) AS losses
    FROM (VALUES
        (me.pts + coalesce(a.pts, 0), opp.pts, false),
        (me.reb + coalesce(a.reb, 0), opp.reb, false),
        (me.ast + coalesce(a.ast, 0), opp.ast, false),
        (me.tpm + coalesce(a.tpm, 0), opp.tpm, false),
        (me.stl + coalesce(a.stl, 0), opp.stl, false),
        (me.blk + coalesce(a.blk, 0), opp.blk, false),
        (me.tov + coalesce(a.tov, 0), opp.tov, true),
        ((me.fgm + coalesce(a.fgm, 0)) / nullif(me.fga + coalesce(a.fga, 0), 0), opp.fgm / nullif(opp.fga, 0), false),
        ((me.ftm + coalesce(a.ftm, 0)) / nullif(me.fta + coalesce(a.fta, 0), 0), opp.ftm / nullif(opp.fta, 0), false)
    ) v(mine, theirs, low)
) c
WHERE s.scoring_type IN ('H2H_CATEGORY', 'H2H_MOST_CATEGORIES')
  AND tm.result IS NOT NULL                 -- skip weeks still being played
ORDER BY tm.matchup_period, tm.matchup_id, tm.team_id;
