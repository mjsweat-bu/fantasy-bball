-- League page (dashboard /api/league): every matchup of every season, with how many fantasy days its
-- week had (ESPN's scoring periods per matchup period: the opening week is short, some weeks span two).
-- Byes have no away team. winner is HOME / AWAY / TIE, or UNDECIDED while a week is being played.
-- The playoff bracket (winners vs consolation games) is worked out in analysis/league_state.py:
-- core.matchups has no playoff tier for these seasons.
SELECT
    m.season,
    m.matchup_id,
    m.matchup_period,
    m.is_playoff,
    m.home_team_id,
    m.away_team_id,
    m.home_points,
    m.away_points,
    m.home_cat_wins,
    m.away_cat_wins,
    m.cat_ties,
    m.winner,
    d.days
FROM core.matchups m
LEFT JOIN (
    SELECT season, matchup_period, count(*) AS days
    FROM raw.espn_matchup_days
    GROUP BY season, matchup_period
) d ON d.season = m.season AND d.matchup_period = m.matchup_period
ORDER BY m.season, m.matchup_period, m.matchup_id;
