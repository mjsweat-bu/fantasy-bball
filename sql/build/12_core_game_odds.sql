-- core.game_odds: betting lines for NBA games, one row per team per game: DraftKings, except
-- 2025 (2024-25), when ESPN carried only ESPN BET (`book` says which). Same grain and PK as
-- core.team_schedule (espn_game_id x pro_team_id). Only games with a line appear: left join
-- core.team_schedule to keep games without one.
-- Source: raw.espn_game_odds (python -m fbb.ingest_odds). Checks: python -m fbb.validate game_odds
--
-- Close = the line ESPN marks close, else its current one (seasons 2022 and 2023 only have current).
-- Open = the opening line, where ESPN kept it (from season 2024; null before).
-- Coverage: 2022-2025 nearly every game (2025 is ESPN BET); 2026 from 2025-11-25 on (DraftKings' start on
-- ESPN). A few early-DraftKings games and one ESPN BET game (401704726) lack a spread, total or moneyline.
--   season, espn_game_id, pro_team_id, team, opponent, is_home, game_date: from core.team_schedule
--                       (ESPN abbreviations PHL / PHO; core.nba_team_abbrev() for core.player_games)
--   spread_open / spread_close   this team's point spread; negative = favorite (-4.5 = favored by 4.5).
--                                The two rows of a game are opposite signs.
--   total_open / total_close     game over/under (same on both rows)
--   moneyline_open / _close      this team's American moneyline (-192 = bet 192 to win 100; +160 = bet 100 to win 160)
--   win_prob                     chance this team wins from the close moneylines, vig removed:
--                                implied(ml) / (implied(ml) + implied(opponent ml)), where
--                                implied(ml) = -ml / (-ml + 100) if ml < 0 else 100 / (ml + 100).
--                                The two rows of a game sum to 1.
--   implied_pts_open / _close    points the line implies for this team: total / 2 - spread / 2
--                                (NO -4.5, total 236.5 -> NO 120.5, DAL 116.0). Open needs both opens.
--   team_pts / opponent_pts      final score from the NBA box scores (core.player_games), matched by team pair and date;
--                                null until played, and for a postponed game
--   covered                      team_pts + spread_close > opponent_pts; null on a push or before the game
--   went_over                    team_pts + opponent_pts > total_close; null on a push or before the game
--   favorite_flag                ESPN's favorite flag for this side (true for one side; can be null)
--   details                      ESPN's summary of the close line, e.g. 'NO -4.5' (the favorite's side)
--   book                         the sportsbook: 'DraftKings', or 'ESPN BET' (season 2025 only)
--   line_fetched_at              when the line was fetched; a game's line is final once fetched after tip
-- ESPN's spreadWinner / moneylineWinner fields are always false in these payloads, so covered and
-- went_over come from the box scores instead.
-- A postponed game (core.team_schedule.postponed) keeps its id, date and pre-postponement line with null scores
-- (e.g. 401585204 UTA-GSW, 2024-01-17); ESPN lists the make-up game under a new id, with its own line and score.

DROP TABLE IF EXISTS core.game_odds CASCADE;
CREATE TABLE core.game_odds AS
WITH lines AS (
    SELECT
        t.season, t.espn_game_id, t.pro_team_id, t.team, t.opponent, t.is_home, t.game_date,
        o.payload,
        o.fetched_at,
        CASE WHEN t.is_home THEN o.payload -> 'homeTeamOdds' ELSE o.payload -> 'awayTeamOdds' END AS side,
        CASE WHEN t.is_home THEN o.payload -> 'awayTeamOdds' ELSE o.payload -> 'homeTeamOdds' END AS opp_side,
        -- the top-level spread is the home team's line
        CASE WHEN t.is_home THEN 1 ELSE -1 END * core.american_num(o.payload ->> 'spread') AS top_spread
    FROM core.team_schedule t
    JOIN raw.espn_game_odds o USING (espn_game_id)
    WHERE o.payload IS NOT NULL
),
priced AS (
    SELECT
        l.*,
        -- impossible values from ESPN become null (seen: an opening total of 29.5 for 401584944, a typo of 229.5)
        CASE WHEN abs(x.spread_close) <= 40 THEN x.spread_close END          AS spread_close,
        CASE WHEN abs(x.spread_open) <= 40 THEN x.spread_open END            AS spread_open,
        CASE WHEN x.total_close BETWEEN 150 AND 300 THEN x.total_close END   AS total_close,
        CASE WHEN x.total_open BETWEEN 150 AND 300 THEN x.total_open END     AS total_open,
        coalesce(core.american_num(l.side #>> '{close,moneyLine,american}'),
                 core.american_num(l.side #>> '{current,moneyLine,american}'),
                 core.american_num(l.side ->> 'moneyLine'))                  AS moneyline_close,
        core.american_num(l.side #>> '{open,moneyLine,american}')            AS moneyline_open,
        coalesce(core.american_num(l.opp_side #>> '{close,moneyLine,american}'),
                 core.american_num(l.opp_side #>> '{current,moneyLine,american}'),
                 core.american_num(l.opp_side ->> 'moneyLine'))              AS opp_moneyline_close
    FROM lines l
    CROSS JOIN LATERAL (SELECT
        coalesce(core.american_num(l.side #>> '{close,pointSpread,american}'),
                 core.american_num(l.side #>> '{current,pointSpread,american}'),
                 l.top_spread)                                               AS spread_close,
        core.american_num(l.side #>> '{open,pointSpread,american}')          AS spread_open,
        coalesce(core.american_num(l.payload #>> '{close,total,american}'),
                 core.american_num(l.payload #>> '{current,total,american}'),
                 core.american_num(l.payload ->> 'overUnder'))               AS total_close,
        core.american_num(l.payload #>> '{open,total,american}')             AS total_open
    ) x
),
implied AS (
    SELECT
        p.*,
        CASE WHEN p.moneyline_close < 0 THEN -p.moneyline_close / (-p.moneyline_close + 100)
             ELSE 100 / (p.moneyline_close + 100) END                         AS p_team,
        CASE WHEN p.opp_moneyline_close < 0 THEN -p.opp_moneyline_close / (-p.opp_moneyline_close + 100)
             ELSE 100 / (p.opp_moneyline_close + 100) END                     AS p_opp
    FROM priced p
),
scores AS (
    -- team points per game from the NBA box scores (NBA abbreviations: PHI / PHX)
    SELECT game_date, team, opponent, sum(pts) AS pts
    FROM core.player_games
    GROUP BY game_date, team, opponent
)
SELECT
    i.season,
    i.espn_game_id,
    i.pro_team_id,
    i.team,
    i.opponent,
    i.is_home,
    i.game_date,
    i.spread_open,
    i.spread_close,
    i.total_open,
    i.total_close,
    i.moneyline_open,
    i.moneyline_close,
    round(i.p_team / nullif(i.p_team + i.p_opp, 0), 4)                        AS win_prob,
    i.total_open / 2 - i.spread_open / 2                                       AS implied_pts_open,
    i.total_close / 2 - i.spread_close / 2                                     AS implied_pts_close,
    sc.team_pts,
    sc.opponent_pts,
    CASE WHEN sc.team_pts + i.spread_close > sc.opponent_pts THEN true
         WHEN sc.team_pts + i.spread_close < sc.opponent_pts THEN false END   AS covered,
    CASE WHEN sc.team_pts + sc.opponent_pts > i.total_close THEN true
         WHEN sc.team_pts + sc.opponent_pts < i.total_close THEN false END    AS went_over,
    (i.side ->> 'favorite')::boolean                                           AS favorite_flag,
    i.payload ->> 'details'                                                    AS details,
    i.payload #>> '{provider,name}'                                            AS book,
    i.fetched_at                                                               AS line_fetched_at
FROM implied i
-- This team pair's box score on the scheduled date only. A postponed game keeps its first date and id in ESPN's
-- schedule, and its make-up gets a new id with its own line (401810499 MIN-GSW, dated 2026-01-24, was made up
-- on 01-25 as 401857824), so a looser date match hands a postponed game the score of the make-up or of another
-- meeting days away (401360347 DEN-GSW, 2021-12-30, took 12-28's). Postponed games keep null scores.
LEFT JOIN LATERAL (
    SELECT s.pts AS team_pts, so.pts AS opponent_pts
    FROM scores s
    JOIN scores so ON so.game_date = s.game_date AND so.team = s.opponent AND so.opponent = s.team
    WHERE s.team = core.nba_team_abbrev(i.team)
      AND s.opponent = core.nba_team_abbrev(i.opponent)
      AND s.game_date = i.game_date
) sc ON true;

ALTER TABLE core.game_odds ADD PRIMARY KEY (espn_game_id, pro_team_id);
CREATE INDEX ON core.game_odds (season, game_date);
