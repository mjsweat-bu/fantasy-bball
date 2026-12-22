# Data contracts

What each raw table promises, so you can build `core.*` tables on top of it.
Raw tables are filled by the loaders in `src/fbb/` and are never rebuilt by `sql/build`;
`core.*` tables are rebuilt from them on every refresh.

---

## raw.espn_matchup_days

**Grain:** one row per fantasy day (ESPN "scoring period") per season, for the whole season,
including days not played yet.

| Column | Type | Notes |
|---|---|---|
| `season` | int | **PK.** ESPN season = year the NBA season ends (2026-27 → 2027) |
| `scoring_period` | int | **PK.** Day number, 1 = opening night |
| `matchup_period` | int | The fantasy week that day belongs to. Null = a past day with no fantasy games |
| `fetched_at` | timestamptz | When the row was last written |

**Joins to**
- `raw.espn_pro_schedule` / your `core.team_schedule`: on `(season, scoring_period)`
- `core.matchups`, `core.team_matchups`: on `(season, matchup_period)`
- `core.player_days`: on `(season, scoring_period)`

**Freshness**
- Played days are copied from the box-score load; future days are asked of ESPN once.
- Future days ESPN can't place yet (2027: days 119-146, the playoff rounds before the
  bracket exists) are missing, not null, and are re-asked on every refresh until they appear.

**Gotchas**
- Weeks are not always 7 days: opening week is short, and playoff rounds span 2 weeks
  (`settings.scheduleSettings.playoffMatchupPeriodLength`). Never derive a week from a weekday.
- `scoring_period` is a fantasy day, not a calendar date. Get the date from the pro schedule.

---

## raw.espn_pro_schedule (input for core.team_schedule)

**Grain:** one row per season; `payload` holds the full NBA schedule as JSON, future games included.

| Column | Notes |
|---|---|
| `season` | **PK** |
| `payload` | JSON, see paths below |

**JSON paths**
```
payload -> 'settings' -> 'proTeams'                    array, one element per NBA team (plus FA, id 0)
  team ->> 'id'                                        ESPN pro team id (join ref.pro_teams.pro_team_id)
  team -> 'proGamesByScoringPeriod'                    object: { "<scoring period>": [game, ...] }
    game ->> 'id'                                      ESPN game id
    game ->> 'date'                                    start time, epoch milliseconds (UTC)
    game ->> 'homeProTeamId' / 'awayProTeamId'
    game ->> 'scoringPeriodId'                         the fantasy day
    game ->> 'statsOfficial'                           true once ESPN's stats are final; false before, and for postponed games
```

**Freshness**
- Refetched on every load of the season (`fbb.ingest`), so `statsOfficial` is as of the last refresh. Past seasons
  keep their last fetch.

**Gotchas**
- A postponed game stays listed under its first date and id with `statsOfficial` false (`validForLocking` is
  usually false too, not always); the make-up game gets a new id. `core.team_schedule.postponed` flags it: the
  day is over (6 AM Eastern the next morning), the stats aren't official, and neither team has a box score that
  day. 2022-2026 have 23 (11 of them COVID, Dec 2021; 3 the LA fires, Jan 2025). One played game (401810087,
  2025-11-15) was never made official; its box scores keep it from being flagged.
- Each game is listed under **both** teams. Unnesting gives one row per team per game,
  which is what a team schedule wants, but counting games across all rows doubles them.
- `date` is UTC. Convert to Eastern before taking the date, or late West-coast games land
  on the next day: `(to_timestamp((g->>'date')::bigint / 1000.0) AT TIME ZONE 'America/New_York')::date`
- Unnesting pattern (same one `sql/build/09_core_player_games.sql` uses):
  `jsonb_array_elements(payload #> '{settings,proTeams}')` → `jsonb_each(team -> 'proGamesByScoringPeriod')` → `jsonb_array_elements(each.value)`
- ESPN team abbreviations differ from the NBA's for two teams (PHL/PHI, PHO/PHX).
  Use `core.nba_team_abbrev()` when joining to `core.player_games`.

---

## raw.espn_injury_daily

**Grain:** one row per day (`snapshot_date`, US Eastern) per ESPN player in the player pool, rostered
and free agents alike. Append-only history, written by `src/fbb/ingest_injuries.py`; never rebuilt.

| Column | Type | Notes |
|---|---|---|
| `snapshot_date` | date | **PK.** Eastern date of the capture (ESPN's fantasy days are Eastern) |
| `espn_player_id` | int | **PK.** Joins `core.players.player_id`, `core.player_days.player_id`, `ref.player_xwalk.espn_player_id` |
| `season` | int | Season under way on `snapshot_date` (2026-27 → 2027) |
| `captured_at` | timestamptz | When ESPN answered for the capture that fills the row (see Freshness); every column below except `first_*` is from it |
| `player_name` | text | `player.fullName` |
| `pro_team_id` / `pro_team` | int / text | `player.proTeamId` and its ESPN abbreviation (PHL / PHO; `FA` = no NBA team) |
| `injury_status` | text | `player.injuryStatus`: ACTIVE, DAY_TO_DAY, OUT, SUSPENSION. **Null** = ESPN sent no tag (mostly deep free agents) |
| `injured` | bool | `player.injured` (true for OUT, false for DAY_TO_DAY) |
| `active` | bool | `player.active` |
| `roster_status` | text | Pool entry `status`: ONTEAM, FREEAGENT, WAIVERS |
| `on_team_id` | int | Fantasy team holding the player, 0 = none |
| `percent_owned` / `percent_started` | numeric | `player.ownership`; null on `box_scores` rows |
| `last_news_at` | timestamptz | `player.lastNewsDate` (epoch ms): ESPN's latest news item on him; null on `box_scores` rows |
| `source` | text | `player_pool` (kona_player_info, the whole pool) or `box_scores` (backfill, rostered players only) |
| `first_captured_at` / `first_injury_status` | timestamptz / text | Earliest capture that day and its tag |

**Freshness**
- Every `python -m fbb.refresh` / `python -m fbb.ingest` of the current season writes a snapshot from the
  player pool it already fetches (no extra request), in the same transaction as `raw.espn_players`.
  `--skip-load` writes none. `python -m fbb.ingest_injuries` saves only the snapshot (2 requests).
- Several captures in a day merge into one row. A `player_pool` capture fills the row ahead of any
  `box_scores` one, whatever their times (box-score player objects have no ownership or news fields);
  among captures of the same source the latest wins. `first_*` keep the earliest capture of any source.
  The rule doesn't depend on load order, so re-running a load or the backfill gives the same table;
  `captured_at` can move back only when a pool capture replaces a later box-score one.
- A day without a load has no rows. Nothing can recover a missed day: ESPN never returns past tags.
- History starts 2026-11-12. `python -m fbb.ingest_injuries --backfill` rebuilt the days before the
  table existed from player objects already stored in `raw.espn_players` and `raw.espn_scoring_periods`
  (each load's tags are as of its `fetched_at`): 2026-11-12, 11-16 and 11-18 cover rostered players
  only (~220-280); 2026-12-09 onward covers the whole pool (~1,100). The first backfill ran before the
  pool-first rule, so on 2026-12-09 the 278 rostered players' rows came from `box_scores` (same tags,
  null ownership / news fields) until a rerun of `--backfill` while `raw.espn_players` still holds that load. Past seasons have no history: they were all
  loaded in Nov 2026, so their stored tags describe Nov 2026, and the backfill skips them.

**Gotchas**
- A tag is as of `captured_at`, not as of the day's games. A load after tip-off can show the result of
  that night's game (hurt in the game → OUT). For "status before the game" compare `captured_at` (or
  `first_captured_at`) with the tip-off time: `core.team_schedule` keeps only `game_date`; the time is
  `game ->> 'date'` (epoch ms, UTC) in `raw.espn_pro_schedule`.
- ESPN has no expected-return date on this payload (`injuryDetails` isn't sent by `kona_player_info`).
- Statuses are ESPN's: a DAY_TO_DAY player often plays. Don't read DAY_TO_DAY as out.
- `pro_team` uses ESPN abbreviations. Use `core.nba_team_abbrev()` before joining to `core.player_games`.

---

## raw.espn_game_odds (input for core.game_odds)

**Grain:** one row per NBA game, regular season from 2021-22 (the games in `core.team_schedule`).
Filled by `src/fbb/ingest_odds.py` from ESPN's core API, one request per game, no login:
`https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{id}/competitions/{id}/odds`.

| Column | Type | Notes |
|---|---|---|
| `espn_game_id` | bigint | **PK.** Same id as `core.team_schedule.espn_game_id` (ESPN's event and competition id) |
| `season` | int | ESPN season (2026-27 → 2027) |
| `payload` | jsonb | The provider item named exactly as the season's book, slimmed (below): `DraftKings`, or `ESPN BET` for season 2025. **Null = ESPN had no line from that book** when fetched |
| `fetched_at` | timestamptz | Last fetch |

**JSON paths** (prices are strings in `american`: `'-4.5'`, `'+160'`, `'236.5'`; parse with `core.american_num()`)
```
payload -> 'provider' ->> 'name'                    'DraftKings' (provider id 40 until ~2025, then 100); 'ESPN BET' (58) in 2025
payload ->> 'details'                               'NO -4.5': the favorite and its spread
payload ->> 'spread'                                the HOME team's spread (negative = home favored)
payload ->> 'overUnder'                             total (current)
payload -> 'open' | 'close' | 'current'             game total: -> 'total' / 'over' / 'under' ->> 'american'
payload -> 'homeTeamOdds' | 'awayTeamOdds'
  ->> 'favorite'                                    boolean
  ->> 'moneyLine' / 'spreadOdds'                    current moneyline / spread price, numbers
  -> 'team' ->> 'id'                                ESPN team id = ref.pro_teams.pro_team_id
  -> 'open' | 'close' | 'current'
     -> 'pointSpread' | 'spread' | 'moneyLine' ->> 'american'    that side's spread / spread price / moneyline
```

**Freshness**
- Lines appear about a day before tip. Every load re-fetches games from yesterday to tomorrow (Eastern),
  so the stored line is the closing line once a game has been fetched after it started. A re-fetch that finds
  no item from its book keeps the line already stored.
- A game fetched with no line is not asked again (except inside that window). `fbb.refresh` runs the daily load;
  `python -m fbb.ingest_odds --backfill [first last]` fills every game without a row.

**Gotchas**
- Slimmed to save space: `$ref`, `links`, `logos`, `propBets` are dropped; price objects keep only `american`
  (ESPN also sends value / decimal / fraction / display strings); `team` keeps only `{id}` from its `$ref`.
- One book per season (`BOOKS` in fbb.ingest_odds): `DraftKings`, except season 2025, `ESPN BET`. In-game items
  (`DraftKings - Live Odds`, `ESPN Bet - Live Odds`) and other books are ignored, with no fallback within a season.
- Which parts exist depends on the season: seasons 2022 and 2023 have only `current` (no `open` or `close`,
  game or team side); from 2024 items have `open`, `close` and `current`. core.game_odds uses close, else current.
- Coverage (loaded 2026-12-19): 2022-2024 have DraftKings on ~99% of games. 2025 (2024-25) has no DraftKings on
  ESPN at all, so that season stores ESPN BET (provider 58). 2026 has DraftKings from 2025-11-25 on (~80% of the
  season); 2027 every game so far. To change a season's book, delete its null rows and re-run the backfill.
- One ESPN BET game (401704726, UTA-CHI 2024-11-04) has no spread, though its total and moneylines are there.
- DraftKings' first days on ESPN (2025-11-24 to 26, plus 3 games on 2023-01-25) have partial items: a spread
  with no total, or a total with no moneyline.
- The favorite's `pointSpread` can lack `value`; read `american`.
- On a handful of games (e.g. 2024-04-02 PHL +5.5 with moneyline -148) the spread and moneyline name different
  favorites. That's ESPN's data as sent; nothing corrects it.
- `spreadWinner` / `moneylineWinner` are always false: don't use them. core.game_odds works out covered /
  over from the NBA box scores.
- ESPN abbreviations in `details` are ESPN's display ones (`NO`, `GS`, `NY`, `SA`, `UTAH`, `WSH`), not
  `ref.pro_teams`. Join on `team ->> 'id'`, not on `details`.

---

## raw.espn_box_scores (fallback input for core.player_games)

**Grain:** one row per finished NBA game, current season. Filled by `src/fbb/ingest_espn_box.py` from ESPN's
site API, one request per game, no login: `https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={id}`.
Only games stats.nba.com hasn't delivered are fetched (no `raw.nba_game_logs` row for the home team on that
date), unless `--since DATE` asks for every game from a date (used to compare the sources).

| Column | Type | Notes |
|---|---|---|
| `espn_game_id` | bigint | **PK.** Same id as `core.team_schedule.espn_game_id` |
| `season` | int | ESPN season (2026-27 → 2027) |
| `game_date` | date | Eastern date from `raw.espn_pro_schedule` (the date stats.nba.com's `GAME_DATE` uses) |
| `payload` | jsonb | The summary slimmed by `ingest_espn_box.slim()` (below); only games with status completed are stored |
| `fetched_at` | timestamptz | Last fetch |

**JSON paths** (ESPN's field names; every stat is a string)
```
payload ->> 'id' / 'date'                            ESPN game id; tip time, UTC ('2026-12-20T21:00Z')
payload -> 'season' ->> 'year' / 'type'              2027; 2 = regular season, 3 = playoffs, 5 = play-in
payload -> 'status' ->> 'name' / 'completed'         'STATUS_FINAL', true
payload -> 'competitors' -> n                        ->> 'homeAway' ('home'/'away'), 'winner', 'score';
                                                     -> 'team' ->> 'id' (= ref.pro_teams.pro_team_id), 'abbreviation'
payload -> 'players' -> n -> 'team' ->> 'id'         the side
  -> 'athletes' -> n
     -> 'athlete' ->> 'id' / 'displayName'           ESPN player id (= ESPN fantasy player id)
     ->> 'starter' / 'didNotPlay' / 'reason' / 'ejected'
     -> 'stats' ->> 'MIN' 'PTS' 'REB' 'OREB' 'DREB' 'AST' 'STL' 'BLK' 'TO' 'PF' '+/-'   '38', '+5'
     -> 'stats' ->> 'FG' / '3PT' / 'FT'              made-attempted: '7-13'
```

**How core.player_games uses it** (`sql/build/09_core_player_games.sql`, via `core.espn_box_scores`)
- A game comes from ESPN only while `raw.nba_game_logs` has no rows for its home team on its date; once
  stats.nba.com delivers it, its rows win (the ESPN row stays in raw, unused). Whole game, never mixed.
- `game_id` = the ESPN game id as text (`'401910151'`; stats.nba.com ids start with `'00'`), `source = 'espn'`.
- `nba_player_id` from `ref.player_xwalk` (ESPN ids matched to exactly one NBA id). A player with no
  stats.nba.com history yet (a debut during an outage) has no NBA id and is left out; fbb.validate lists
  him: add `(nba id, espn id)` to `ref.player_xwalk_manual`.
- Teams through `ref.pro_teams` and `core.nba_team_abbrev()` (PHI / PHX); `player_name` is the one
  stats.nba.com last used for him. Players with `didNotPlay` (empty stats) are dropped, as stats.nba.com
  has no row for them; players who checked in for seconds have `MIN '0'` in both.

**Freshness**
- `fbb.refresh` (current season only; past seasons stay stats.nba.com only) and the dashboard-site
  workflow run it after `fbb.ingest_nba`. Games still in progress or postponed aren't stored and are asked
  again next run; fallback games from the last two days are re-fetched for stat corrections.

**Gotchas** (compared 2026-12-07..20: 1,909 player-games in both sources, the same players in every game)
- Rows equal on all 11 stats and minutes: 98.8%. Per stat: pts, stl, fg3m, fgm, ftm, fta, pf, +/- 100%;
  reb / oreb / ast 99.9%, blk 99.95%, fga 99.8%, tov 99.7% (stat corrections: mostly the latest day, where
  the stats.nba.com copy was a day old). Minutes 99.4%: ESPN is 1 minute higher on 7 rows (rounding), and
  one game (401937110, 2026-12-10) has two pairs of players with minutes swapped by 5.
- The summary response is ~0.5 MB (play-by-play, news, odds); the slimmed payload is ~20 KB.
- `boxscore.players[].statistics[].athletes[].stats` is a positional array matching that block's `names`;
  slim() zips them, so a column ESPN adds or reorders can't shift the values.
- Site-API abbreviations are ESPN's display ones (`PHX`, `GS`, `NY`, `SA`, `UTAH`, `WSH`); the build reads
  the team id instead.

