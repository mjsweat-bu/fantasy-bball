-- League page (dashboard /api/league): each team's category totals in every matchup of the category
-- seasons (2022 on), one row per team per matchup. FG% and FT% are left out on purpose: the page
-- divides summed makes by summed attempts.
SELECT
    c.season,
    c.matchup_id,
    c.matchup_period,
    c.team_id,
    max(c.value) FILTER (WHERE c.stat_name = 'PTS') AS "PTS",
    max(c.value) FILTER (WHERE c.stat_name = 'REB') AS "REB",
    max(c.value) FILTER (WHERE c.stat_name = 'AST') AS "AST",
    max(c.value) FILTER (WHERE c.stat_name = '3PM') AS "3PM",
    max(c.value) FILTER (WHERE c.stat_name = 'STL') AS "STL",
    max(c.value) FILTER (WHERE c.stat_name = 'BLK') AS "BLK",
    max(c.value) FILTER (WHERE c.stat_name = 'TO')  AS "TO",
    max(c.value) FILTER (WHERE c.stat_name = 'FGM') AS "FGM",
    max(c.value) FILTER (WHERE c.stat_name = 'FGA') AS "FGA",
    max(c.value) FILTER (WHERE c.stat_name = 'FTM') AS "FTM",
    max(c.value) FILTER (WHERE c.stat_name = 'FTA') AS "FTA"
FROM core.matchup_categories c
JOIN core.seasons s ON s.season = c.season
WHERE s.scoring_type IN ('H2H_CATEGORY', 'H2H_MOST_CATEGORIES')
GROUP BY c.season, c.matchup_id, c.matchup_period, c.team_id
ORDER BY c.season, c.matchup_period, c.matchup_id, c.team_id;
