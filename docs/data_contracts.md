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
```

**Gotchas**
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
