-- What happened to the players this league dropped? One row per season (plus all of them): how many were claimed by
-- another team, or taken back by the same one, within 7 and 28 days. analysis/dynasty.py uses the 28-day share.
--
-- Only executed drops with 28 more days of transactions after them in that season, so every drop had the same chance to be
-- claimed. The next add of the player that season decides who got him.
WITH items AS (
    SELECT season, player_id, item_type, happened_at, from_team_id, to_team_id
    FROM core.transaction_items
    WHERE status = 'EXECUTED' AND item_type IN ('ADD', 'DROP', 'TRADE')
),
season_end AS (
    SELECT season, max(happened_at) AS last_move FROM items GROUP BY season
),
drops AS (
    SELECT d.season, d.from_team_id, d.happened_at, a.to_team_id, a.happened_at - d.happened_at AS wait
    FROM items d
    JOIN season_end e USING (season)
    LEFT JOIN LATERAL (
        SELECT n.to_team_id, n.happened_at
        FROM items n
        WHERE n.item_type = 'ADD' AND n.to_team_id IS NOT NULL
          AND n.season = d.season AND n.player_id = d.player_id AND n.happened_at > d.happened_at
        ORDER BY n.happened_at
        LIMIT 1
    ) a ON true
    WHERE d.item_type = 'DROP' AND d.from_team_id IS NOT NULL
      AND d.happened_at <= e.last_move - interval '28 days'
)
SELECT
    coalesce(season::text, 'all')                                                                  AS season,
    count(*)                                                                                       AS drops,
    round(avg((coalesce(wait <= interval '7 days' AND to_team_id <> from_team_id, false))::int::numeric), 3)  AS claimed_7d,
    round(avg((coalesce(wait <= interval '28 days' AND to_team_id <> from_team_id, false))::int::numeric), 3) AS claimed_28d,
    round(avg((coalesce(wait <= interval '28 days' AND to_team_id = from_team_id, false))::int::numeric), 3)  AS taken_back_28d
FROM drops
GROUP BY GROUPING SETS ((season), ())
ORDER BY season;
