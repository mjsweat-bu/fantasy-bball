-- League page (dashboard /api/league): every season's teams with their managers.
-- One row per team per owner (core.team_owners): a co-owned team has two rows, the primary first.
-- Team ids and names change between seasons, so the page follows managers (member_id), not teams.
-- The dashboard never shows team_name / abbrev / display_name: fbb.owners.anonymize_teams swaps in owner labels
-- built from full_name.
SELECT
    t.season,
    t.team_id,
    t.team_name,
    t.abbrev,
    t.wins, t.losses, t.ties,
    t.playoff_seed,
    t.final_rank,                       -- null while the season is being played
    t.acquisitions,                     -- ESPN's season counters
    t.trades,
    t.faab_spent,
    o.member_id,
    coalesce(o.is_primary, false)       AS is_primary,
    m.display_name,
    m.full_name
FROM core.teams t
LEFT JOIN core.team_owners o ON o.season = t.season AND o.team_id = t.team_id
LEFT JOIN core.members m     ON m.member_id = o.member_id
ORDER BY t.season, t.team_id, o.is_primary DESC NULLS LAST, o.member_id;
