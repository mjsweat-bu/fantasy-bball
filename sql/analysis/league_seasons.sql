-- League page (dashboard /api/league): every season's format, size and progress.
-- 2020-21 were points leagues (H2H_POINTS); 2022 on is 9-category most-categories.
SELECT
    season,
    scoring_type,
    num_teams,
    regular_season_matchups,
    playoff_teams,
    current_matchup_period,
    fetched_at                          -- when the league was last read from ESPN ("as of")
FROM core.seasons
ORDER BY season;
