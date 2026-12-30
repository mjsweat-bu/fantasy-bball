# Fantasy basketball league database

ESPN fantasy basketball league data → Postgres (hosted on Neon, or local Docker) → SQL tables for notebooks and analysis.
Data comes from ESPN's fantasy API through [espn_api](https://github.com/cwendt94/espn-api).
Layout follows `cfb-project`: raw JSON tables, numbered `sql/build` scripts that rebuild `core.*`, and a `src/fbb` package.

DISCLAIMER: This whole repo was made using AI.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # set a password
cp .api.env.example .api.env    # league id, and cookies for a private league
```

Analysis only (no ESPN/NBA loading, Jupyter UI or ML libraries, e.g. a cloud session):
`pip install -r requirements-analysis.txt` instead. It installs in about 15 seconds; its versions
match `requirements.txt`, and `tests/test_requirements.py` keeps the two in sync.

**Database:** set `DATABASE_URL` in `.env` to the Neon connection string (`...?sslmode=require`).
Everything (refresh, ingest, `read_query`, `trade_eval.py`, notebooks) connects there, and no Docker is needed.
For a local database instead, leave `DATABASE_URL` unset and run `docker compose up -d` (Postgres 16 on localhost:5433).

**HTTPS-only machines** (e.g. a Claude cloud session behind a proxy, where port 5432 is blocked): reads
(`read_sql`, `read_query`, `trade_eval.py`, notebooks) switch to Neon's SQL-over-HTTP endpoint automatically.
`FBB_DB_TRANSPORT=tcp|http|auto` overrides this (default `auto`: http only when `DATABASE_URL` is a Neon
host and port 5432 is unreachable). Refresh and ingest always need a normal Postgres connection.
Use a read-only role there (e.g. `analyst`).

**Private leagues** need two cookies from a logged-in browser session on fantasy.espn.com
(dev tools → Application → Cookies): `espn_s2` and `SWID` (keep the `{}` braces). Put them in `.api.env`.
They expire every few months; refresh them if loads start returning 401.

## Loading data

```bash
python -m fbb.refresh --history     # first time: every season the league has existed
python -m fbb.refresh               # daily: current season (new days + last 3 refetched); the dashboard-site
                                    # workflow also runs it in GitHub Actions (dashboard/README.md, requirements-refresh.txt)
python -m fbb.refresh --skip-load   # rebuild tables only
python -m fbb.validate              # data checks only (also run at the end of every refresh)
python -m fbb.ingest_injuries       # only today's ESPN injury tags (refresh saves them too)
```

Seasons are named by the year they end (2026-27 = **2027**). Full detail (daily box scores,
transactions, player pool) is available from 2019; earlier seasons have league, schedule and draft only.
A full season is ~350 requests (one per day for box scores, one per day for transactions).

## Tables

| Table | Grain |
|---|---|
| `core.seasons` | season: league name, scoring type, team count, playoff settings |
| `core.scoring_items` | season × stat: categories or point values |
| `core.members` | ESPN user (manager) |
| `core.teams` | season × fantasy team: record, PF/PA, seed, final rank, moves, FAAB |
| `core.team_owners` | season × team × manager |
| `core.rosters` | roster as of the latest load |
| `core.matchups` / `core.team_matchups` | matchup / team × matchup (W/L, points, cats) |
| `core.matchup_categories` | team × matchup × category (category leagues) |
| `core.team_days` | team × day fantasy points |
| `core.player_days` | **team × player × day**: lineup slot, starter flag, fantasy points, stat line |
| `core.players` / `core.player_seasons` | NBA player / player × season (owner, % owned, ADP, ranks) |
| `core.player_stat_splits` | player × season × split (total, last 7/15/30, projected) |
| `core.draft_picks` | pick: round, team, player, auction bid, keeper |
| `core.transactions` / `core.transaction_items` | adds, drops, waivers (with FAAB bids), trades, lineup moves |

### Injury tag history

ESPN only returns today's injury tags, so every load of the current season saves them: one row per
player in ESPN's pool (rostered and free agents) per day. Kept forever, never rebuilt. To save only the
tags (2 requests): `python -m fbb.ingest_injuries`. Columns and gotchas: [docs/data_contracts.md](docs/data_contracts.md).
The lineup tools' P(plays) by tag is fit on it (`python -m fbb.ml.tag_calibration`, under Experiment tracking).

| Table | Grain |
|---|---|
| `raw.espn_injury_daily` | **day × ESPN player** (Eastern date): injury tag, `injured`, NBA team, roster status, % owned, latest news time; `first_*` = earliest capture that day. History starts 2026-11-12 (rostered players only until 2026-12-09) |

### NBA game logs

Every player's game log for every NBA game comes from stats.nba.com (`nba_api`), one request per season per
game type. Backfill with `python -m fbb.ingest_nba 2022 2027`; `fbb.refresh` keeps the current season up to date.
stats.nba.com refuses GitHub's runners, so for the current season ESPN's box scores (`python -m fbb.ingest_espn_box`,
one request per game) fill in every played game stats.nba.com hasn't delivered; its rows replace them once it does
(`source` says which). On 2026-12-07..20 (1,909 player-games in both) the two agree on the same players, 98.8% of rows
on all 11 stats and minutes. Details: [docs/data_contracts.md](docs/data_contracts.md).

| Table | Grain |
|---|---|
| `core.player_games` | NBA player × game: `season_type` (Regular Season / Play-In / Playoffs), opponent, home/away, minutes, box score, `espn_player_id`, ESPN `scoring_period`, `source` (`stats.nba.com`, or `espn` for a fallback game: `game_id` is then the ESPN game id) |
| `core.espn_box_scores` | **ESPN game × ESPN player who played**, every game in `raw.espn_box_scores`, in `core.player_games`' columns, with `nba_player_id` (via `ref.player_xwalk`) and `in_nba_logs` (stats.nba.com has the game too) |
| `core.team_schedule` | NBA team × game: opponent, home/away, fantasy week, `postponed` (never played; ESPN keeps it under its first date, and the make-up game gets a new id), previous game, `days_since_last_game`, `is_back_to_back` (rest skips postponed games; count games with `NOT postponed`; every game appears twice, once per side) |
| `ref.player_xwalk` | NBA player id ↔ ESPN player id, with `match_method` (manual / name / name_team) |
| `ref.player_xwalk_manual` | your hand fixes, kept across rebuilds |
| `ml.player_projections` | **NBA player × game date × model version** (`'3'`, ... = the fbb-projection version that was `@champion`; `'v0'` = the v0 bar on the same rows): P(plays), line given he plays, minutes quantiles, `asof_date`, `scored_at`. Written by `python -m fbb.ml.score` (not rebuilt); each run replaces the rows dated from its as-of day on |
| `ml.breakout_alerts` | **Day × free agent scored**: chance his role grows over the next 28 days, rank (null: can't play), the five inputs, injury tag, teammates out. Written by `python -m fbb.ml.breakout` (not rebuilt); a run replaces its own day only |
| `core.xwalk_unmatched` | NBA players with no ESPN match, most minutes first |

To fix an unmatched player: `INSERT INTO ref.player_xwalk_manual VALUES (<nba id>, <espn id>, 'note');`
then `python -m fbb.refresh --skip-load`.

### Betting lines

DraftKings point spreads, totals and moneylines for NBA games since 2021-22, from ESPN's odds API (one
request per game, no login). 2024-25 is ESPN BET instead (ESPN carried no DraftKings that season; `book` says
which). Gaps: 2025-26 starts 2025-11-25; 2021-22 and 2022-23 have closing lines only, no opening lines.
`fbb.refresh` fetches games from yesterday to tomorrow, which locks in the closing line; backfill with `python -m fbb.ingest_odds --backfill` (resumable). Columns and gotchas:
[docs/data_contracts.md](docs/data_contracts.md).

| Table | Grain |
|---|---|
| `raw.espn_game_odds` | NBA game: the season's book item from ESPN (DraftKings; ESPN BET in 2024-25), slimmed JSON; `payload` null = no line |
| `core.game_odds` | **NBA team × game** (same key as `core.team_schedule`, games with a line only): spread (negative = favorite), total, moneyline (open / close), vig-free `win_prob`, `implied_pts_*`, final score, `covered`, `went_over`, `book` |

Stat lines are `jsonb` keyed by stat name (`stats->>'PTS'`); `ref.*` holds the ESPN id lookups.

```python
from fbb.db import read_query, read_sql
read_query("standings.sql", season=2027)
read_sql("SELECT team_id, team_name FROM core.teams WHERE season = 2027")
```

Use `read_sql` rather than `pd.read_sql(sql, engine)` so the code also runs over HTTPS (see above).

## Analysis

### Dashboard: `dashboard/`

An interactive start/sit page (FastAPI + React) on top of the models below: the day's recommended
lineup and moves, category odds, what-if injury toggles, each player's recent form, the week's
schedule grid and waiver pickups. Setup and run instructions: [dashboard/README.md](dashboard/README.md).

### Start/sit: `analysis/lineup.py`

Picks the lineup for one day that gives the best chance to win the current week's matchup.

```bash
python analysis/lineup.py --team 4                          # today until your last tip-off, then tomorrow
python analysis/lineup.py --team 4 --week                   # plus a lineup for every remaining day of the week
python analysis/lineup.py --team 4 --date 2026-11-18 --avail "Andrew Nembhard=0.3"
python analysis/lineup.py --team 4 --proj blend             # ESPN blend instead of the model projections
```

Player lines and P(plays) come from `ml.player_projections` (`--proj model`, the default; the served
`fbb-projection@champion`). When the table is missing or older than 36 hours, or a player has no rows, the ESPN
blend is used with a warning. Injury tags still apply. They are read live, so each player gets one P(plays) for a
game today and one for later games (`fbb.ml.projections.combine_p_play`, fit by `python -m fbb.ml.tag_calibration`):
- ACTIVE goes through a calibration on the model's P(plays) and projected minutes, higher today. A starter at 0.95 becomes
  0.97 today and 0.93 later; a rotation player the model has at 0.34 after injuries, 0.81 and 0.69; a deep-bench player
  at 0.34, 0.33 and 0.20.
- OUT is 0 today and about 9-33% on later days of the simulated week (by the model's P). On the target day it stays
  0, even tomorrow, so an OUT player is never a pick. IR slot and suspended are 0.
- Any other tag (day-to-day, questionable, ...) caps the model's P(plays) at that tag's chance in `src/fbb/league.py`
  `PLAY_PROB`.

The target day uses its own value (tomorrow gets the later one); `--avail` sets every day.

Lineups lock per game, so today's games that haven't tipped off are still simulated and can be chosen;
starters whose game has tipped keep their slots, and games under way count through ESPN's live score.
In `--week` mode, each later day is optimized with the other days at the best 9-cat lineup, using
today's injury tags. Rerun it each morning.

It reads live from ESPN (rosters, injury tags, the matchup score including today's games), so it needs
only `.api.env` and works before the database is loaded. Each player's per-game line blends this season,
the last 15 days and ESPN's projection. With the blend, ESPN's injury tag sets the chance he plays every game
(`src/fbb/league.py` `PLAY_PROB`, the same table as `daily_lineup.py`: active 100%, probable 90%,
day-to-day 65%, questionable 50%, doubtful 20%, out 0). The rest of the week is simulated for both teams, with each team
starting its best legal lineup every day. Every legal set of your players with a game that day is then scored
on the same random draws, by P(win week). The report lists the recommended lineup, the lineups
statistically tied with it, each player's start/bench impact, and who to start if a starter is ruled out.
[`notebooks/lineup.ipynb`](notebooks/lineup.ipynb) charts the same results.

### Trade evaluator: `analysis/trade_eval.py`

Compares a trade offer with keeping the current roster, using two horizons: the rest of this season
and the next five seasons.

```bash
python analysis/trade_eval.py --team 4 \
    --give "Cameron Boozer" "Jaylen Brown" \
    --get "Trae Young" "James Harden" "Dillon Brooks" \
    --targets PTS AST STL FG3M FT \
    --avail "Stephen Curry=0.6" \
    --alt "Jaylen Brown > Trae Young"
```

`--targets` are the categories you build for (the rest are punted). `--avail` scales a player's
games-played rate (for example, for an injury). `--alt` adds another scenario, written
`"A, B > C / D"`: give A and B, get C, drop D (the drop is optional). Roster spots are counted on
the real rosters, so a player the simulation can't use still fills one. A side pushed over the
18-player limit drops players: you drop your `--drop` players first, then whichever drop keeps the
most simulated category wins; the partner drops its lowest-value players. Neither side drops a
franchise player, and value in later seasons counts (see *Who can be dropped*). A side left with fewer
players than before picks up the best free agents. The dashboard's Trade page counts spots the same
way but drops your lowest-value player instead of searching.
Run `--help` for the rest.

**Who can be dropped** (`analysis/dynasty.py`, shared by the Roster tab, the waiver search and
trades). Rosters carry over from season to season, so a small gain now shouldn't cost a player who
matters for years:

- **Franchise players** are never suggested as drops or streaming spots: the top 60 by 5-year value
  above replacement, and anyone rostered in at least 70% of ESPN leagues. The second rule is for
  proven players in a slump, whom somebody would trade for.
- **Trade pieces** (at least 1.8 points of value after this season) are never streamed or dropped for
  a one-week pickup.
- **Any other swap** has to win 0.14 more categories a matchup for each point of value after this
  season it gives up, and more once fewer than ten matchups are left (0.28 with five), because there
  is less time to earn it back. That allows for drops not being final: 58% of 3,812 drops in this league
  since 2019-20 were claimed by another team within four weeks (`sql/analysis/dropped_players.sql`).
- **Free agents** count for at most 1.5 points. On 16 past dates the values held up for players on a
  roster, but free agents who were promised more did no better than that (`analysis/dynasty_backtest.py`).
- **Nobody is dropped** while there is an open roster spot, or an open IR slot for a player who is out.
- **Prospects** (22 or younger, or too few games to judge) have a minimum value while rostered,
  because an average aging curve misses their upside.

How it values players:

1. **Value:** per-game z-scores in each of the 9 categories, measured against the season's top 156
   players (12 teams × 13 roster spots). FG% and FT% are scored by impact: makes above the pool's
   rate on the player's attempts. Turnovers count against. `z9` sums all nine categories. `zT` sums
   only the target categories, so `z9 − zT` is what a player gives you in categories you punt.
2. **Talent:** this season plus the previous two, weighted 1 / 0.5 / 0.25 per game. Older seasons
   are first adjusted to the player's current age.
3. **Aging curve:** the average year-over-year change in each stat by age, from players with at
   least 20 games in both seasons, smoothed over 3 ages. Also gives expected games played by age.
4. **Dynasty:** value above replacement (players ranked 157-180) × expected share of games,
   projected 5 seasons ahead.
5. **Rest of season:** a Monte Carlo simulation of the whole league over the real NBA schedule.
   Every day each team starts its best legal lineup. Your team ranks players by
   `0.7·zT + 0.3·z9`, every other team by `z9`. The simulated weeks play out the real H2H schedule
   and the 6-team playoff bracket. Output: expected categories won, P(win week), P(playoffs) and
   P(title). Teams the trade doesn't touch reuse the same random draws, so differences between
   scenarios come from the trade, not from noise.

Player ages come from stats.nba.com and are cached in `data/nba_player_seasons.csv`
(`--refresh-ages` refetches them). The current season's lines always come from `core.player_games`,
so they count every game loaded by the last `python -m fbb.refresh`; the cache only supplies past seasons and ages. A worked example is in
[`docs/trade_2026-11-16_boozer_brown.md`](docs/trade_2026-11-16_boozer_brown.md).

### Daily lineup report: `analysis/daily_lineup.py`

Who to start today to win this week's matchup, and which free agents would help more than someone
on the roster. Reads ESPN live (`fbb.espn_live`) for lineups, injury tags, the week's category totals
and the free-agent pool, which change during the day. Player lines come from `ml.player_projections`
(`--proj model`, default; `--proj blend` or a missing/stale table uses the ESPN blend, with a warning).

```bash
python analysis/daily_lineup.py --team 4              # Markdown report on stdout
python analysis/daily_lineup.py --team 4 --out today.md
python analysis/daily_lineup.py --team 4 --week 6     # preview next week's matchup
python analysis/daily_lineup.py --team 4 --avail "Darius Garland=0.5" --keep "Tyrese Proctor"
```

1. **Lines:** each player's per-game stats blend this season, the last 15 days and ESPN's projection;
   ESPN's injury tag sets the chance he plays (OUT = 0, DTD = 65%). With the model projections the chance
   comes from the model's P(plays) and the tag, one value for today's game and one for later days, as in
   `lineup.py` (a preview week is all later days).
2. **Rest of week:** every remaining day of the matchup, both teams start their best legal lineup
   from the players whose NBA team plays. Added to the totals so far, that gives each category's
   win probability and the chance of winning the week.
3. **Leverage:** a category already decided is worth nothing; a close one is worth a lot. Today's
   lineup maximizes the projected lines weighted by how much each category moves P(win week), so it
   can sit a high-turnover or low-FG% player when those categories are close.
4. **Waiver wire:** the most promising free agents are swapped in for each of your weakest
   droppable players, every remaining day is re-planned, and swaps are ranked by the change in
   P(win week). It's a dynasty league, so franchise players and trade pieces are never offered as drops, and
   dropping anyone else with value in later seasons has to win enough this week (see *Who can be dropped* above).
5. **When to add:** each swap is tried on every day it could happen. Before it the dropped player
   still plays, after it the free agent does. The report gives the best day and the latest day
   that's just as good. Once today's first game has tipped, adds count from tomorrow.

The report shows today's lineup and a lineup for each remaining day (bench order, open slots).
`--week N` previews a later matchup from today's rosters, so you can plan pickups days ahead.
`--avail "Name=p"` sets a player's chance of playing each game (injury news newer than ESPN's tag),
and `--keep` protects players from being suggested as drops. The Claude Code skill
`.claude/skills/matchup-plan` runs it and summarizes the result.

Prints `NO_GAMES` when there are no NBA games today or no matchup this week. A scheduled cloud
session runs it every morning (the environment must allow `lm-api-reads.fantasy.espn.com`).

### Experiment tracking (MLflow): `src/fbb/ml/`

Models are tracked with MLflow, hosted entirely on Neon: runs, metrics and the model registry live in a
separate Postgres database (`mlflow`), and artifacts (models, plots, datasets) in a Neon Object Storage
bucket through its S3 API. The settings are in `.env.example`; without them, runs stay local in `mlruns/`.

```bash
python -m fbb.ml.tracking --check   # log a run, a file and a model, read them back, register the model
python -m fbb.ml.tracking --ui      # browse runs at http://127.0.0.1:5000 (Ctrl+C when done)
```

```python
import mlflow
from fbb.ml import tracking
with tracking.start_run("projections", run_name="baseline", data_cutoff="2026-12-16"):
    mlflow.log_metric("pts_deviance", 0.91)   # every run is tagged with git SHA, branch and data cutoff
```

There's no always-on tracking server: the client writes straight to Postgres and the bucket, so the Neon
compute can scale to zero between runs.

#### Training data: `python -m fbb.ml.features`

One row per player x team game, built from `core.player_games` as known before tip-off: availability
(missed-game streak, share of recent games played), minutes and per-36 rates over several windows, shrunk
FG%/FT%, usage share and position, last season's line, schedule (rest, back-to-backs), opponent pace and
allowed stats, games since returning from an absence (and how long it was), conference standings and the
playoff race (play-in margin, eliminated, clinched), and rotation teammates who sat the team's previous game
(since `FEATURE_VERSION` 7; v4-v6 read tonight's box score). Every column, with the reason it's there, is in `FEATURES` in
`src/fbb/ml/features.py`; labels are played, minutes and the box score. Since `FEATURE_VERSION` 6 the table also
carries the make% inputs (`MAKE_INPUTS`, not tree features): `mk_szn_fgm/fga/ftm/fta`, this season's makes and
attempts before the game, and `mk_prev_*`, last season's totals (2022's from the per-game file). They're built from
the whole history, so rows for a few dates must be taken from a full build (building on a date-filtered
slice would give zero attempts).

- Position: each season's ESPN position from that season's player pool. Past seasons were all fetched on
  2026-11-13 (end-of-period labels); the current season's pool is replaced by every load, so its rows carry the
  in-season position as of the latest load, which is what serving reads. A season with no pool raises.

- Rows cover every game of a player's team during his stints with it, so games he sat are rows too. A rotation
  player's last stint runs to the end of the season, so injuries he never returned from are included, and his first
  stint starts on opening night when he ended last season on the same team as a rotation player (`head_eligible` = 1:
  that first row exists whether or not he played it). Any other stint's first row (a debut, a signing, the first
  game after a trade) is a game played by construction.
- Splits by season: train 2022-2024, validate 2025, test 2026, later seasons live.
- Output: `data/ml/features_v<N>.parquet` (git-ignored, about 25 s to build), logged as a run in the MLflow
  experiment `features` with the file, its SHA-256, the feature catalog and blank rates. `--no-log` skips MLflow.
- `--rotation-min R` sets the rotation cutoff for stint extensions, returns and teammates out (default 15; v4 builds used 10);
  `--fresh-min F` sets it for teammates out only. Such builds get `_rot<R>` / `_fresh<F>` in the file name, both
  values are logged, and `python -m fbb.ml.baseline --features <file>` scores a build.
- `tests/test_ml_features.py` guards against leakage: changing a game's box score, or dropping a player's later
  games, must not move any feature for that game or earlier.
- `python analysis/feature_report.py` writes feature diagnostics as JSON to `data/ml/feature_page/` (git-ignored):
  each feature's spread and signal, opponent and schedule effects, a roster's games, and the rotation cutoff
  rebuilt at several values. Needs the full `requirements.txt` (sklearn, pyarrow) and the database.

#### Baseline and evaluation: `python -m fbb.ml.baseline`

`v0` is the lineup tool's projection rebuilt from game logs, as the bar any model must beat: the same blend
as `daily_lineup.per_game_line` (this season, last 15 days, last season) and, since injury tags have no
history, P(plays) from the share of recent team games played. ESPN projections have no history either, so v0
comes in two versions: `none` drops that term, `prior` puts last season's line in its place. A model has to
beat the better of the two on each metric. P(plays) has three naive versions, fit on train: `share` (recent
share of games played, shrunk), `prev` (by whether he played the team's previous game) and `streak` (by games
missed in a row); the bar uses whichever has the lowest log loss on the validation season, and all three are logged.

```bash
python -m fbb.ml.baseline                  # score train + valid, log one run per version (experiment `projections`)
python -m fbb.ml.baseline --no-log --boot 200
```

`fbb.ml.evaluate` scores any model's predictions (`pred_<column>` next to the feature table):
- Poisson deviance per counting stat (makes and attempts separately, so FG%/FT% follow), minutes MAE, both on
  games played; P(plays) log loss, Brier score and calibration on the availability rows (10+ recent minutes, or last
  season's minutes per game before his first game this season), minus the stint first rows that exist only because
  he played (`evaluate.biased_first_rows`: unextended and not head-eligible).
- `ev_dev_<stat>`: deviance of P(plays) x line on the availability rows, games missed counted as 0 (the number a
  lineup decision uses). `wse_fg_pct` / `wse_ft_pct`: error of the implied FG%/FT%, weighted by attempts.
- Selection score (`compare` only, fixed before any ablation): the relative change in `ev_dev`, averaged over the
  9 categories (FG% and FT% each the mean of their makes and attempts). Negative = b better; the rest is diagnosis.
- Headline numbers on rows that exist when a projection is made, inside the fantasy season: not added by a
  stint extension, dated by the league's last scoring day. Slices: extension rows, missed-game streak,
  10-15 vs 15+ minutes, April, playoff-race flags, teammates out, season.
- 95% intervals from a two-way cluster bootstrap over game dates and players at once. `compare(a, b, ref=...)`
  gives paired differences on the rows of a reference build, and raises if a or b is missing a headline row.
- MLflow metrics are the headline slice only (`metrics_dict`); the full slice table is logged as a CSV artifact.
- The model is logged as an MLflow pyfunc (`fbb.ml.pyfunc`); loading it needs this repo's `fbb` package.
- Tests: `tests/test_ml_baseline.py` checks v0 against `per_game_line` and for leakage; `tests/test_ml_evaluate.py`
  checks the metrics, the bootstrap and `compare`.

#### Models: `python -m fbb.ml.models`

The projection model has the simulator's shape, line = P(plays) x minutes x per-minute rates, all
HistGradientBoosting: a classifier for P(plays) on the availability rows (every feature is known before tip-off since
v7, so it reads them all; the biased stint first rows get v0's streak P(plays) instead, `p_play_fallback`), a
regressor for minutes on games played, and a Poisson-loss rate per counting stat with minutes as the exposure. Makes are attempts x an empirical-Bayes beta-binomial FG%/FT%: a Beta prior per
position plus last season's makes, with a drift strength between seasons, fit by marginal likelihood on the training
player-seasons, then updated with this season's makes before the game (`Composite(make_pct="shrunk")` keeps the feature
table's fixed shrink). Features are pre-binned to HGB's quantile bins, which keeps the minutes-weighted fits fast.

```bash
python -m fbb.ml.models ablate             # build/feature comparisons with default settings, logged to `projections`
python -m fbb.ml.models ablate --no-log --boot 200
python -m fbb.ml.models calibrate          # P(plays): raw vs isotonic (leave-one-season-out) on the current build
python -m fbb.ml.models minutes            # minutes distribution: residual vs quantile HGB vs quantile + CQR
python -m fbb.ml.models makes              # make%: fixed shrink vs beta-binomial
python -m fbb.ml.models makes --loso       # make%: leave-one-season-out check of the prior (no HGB, not logged, CSV in data/ml/makes/)
python -m fbb.ml.models stopping           # early stopping: held-out players vs sklearn's random 10% of rows
python -m fbb.ml.models refit              # final fit: refit at a fixed n_iter (no stopping) vs grouped stopping
python -m fbb.ml.models register           # fit on 2022-24, log to `projections`, register `fbb-projection` (no alias)
python -m fbb.ml.models register --no-register --boot 200   # log the run and model, no registry version; fewer bootstrap resamples
```

Every HGB fit picks its number of trees by early stopping on the same held-out players (10% of the training
players, drawn with the seed), then (`Composite(stopping="refit")`, the default) is refit on all of its rows, the
held-out players included, with early stopping off and `max_iter = ceil(1.1 x the stopped n_iter)` (`refit_mult`,
`--refit-mult`). The leave-one-season-out fits do the same inside each fold, so out-of-fold predictions are built like
the final model. `stopping="grouped"` keeps the early-stopped model and leaves the held-out players out of every HGB
fit (the feature binning and the make% prior, not an HGB, still use them). sklearn's default holds out random rows,
so a player's near-duplicate games land on both sides and the validation loss is optimistic. Each fit's stopped and
final `n_iter_`, best iteration and loss gap are logged, with a hash of the held-out player ids. `n_iter_` includes sklearn's 10
patience trees after the best iteration, and the refit count is not capped at `max_iter`. `--stopping grouped`
reproduces the runs from 77141b5 through 6a28213 (e.g. 0dc6a1f4) and `--stopping auto` the ones before (on every study
but `stopping` and `refit`).

`Composite(minutes_dist=...)` adds a minutes distribution as `minutes_p10` / `_p50` / `_p90` (the line still uses the
mean): quantile-loss HGB, the same widened by conformalized quantile regression, or the mean plus leave-one-season-out
residual quantiles. `fbb.ml.evaluate` scores it with pinball loss and [p10, p90] coverage.

`ablate` is the v4 record (MLflow 19e70a6b): one model per arm on 2022-24, compared on 2025 with
`compare(ref=features_v4)`: rotation cutoff 15 vs 10, teammates-out with vs without (then same-day, so an upper bound),
race group with vs without, and the full model vs the v0 bar. It no longer re-runs (its arms are v4 builds, without
v7's columns) and says so; the other studies use the current build. Results are saved to `data/ml/ablation/` (git-ignored)
before they are logged as one parent run with a nested run per arm. The recorded run (on the v4 builds) used the
earlier availability rows (`min_ewm >= 10` only); a re-run uses the current ones, logs `p_play_pop`, and uses beta-binomial
make% (the current default), so its fgm/ftm numbers differ from that record too.
Tests: `tests/test_ml_models.py`.

#### Serving: `fbb-projection` (`src/fbb/ml/pyfunc.py`)

`register` fits the composite with the current defaults on the training seasons (2022-24), scores 2025 against
the v0 bar, and logs the model as an MLflow pyfunc with a signature and input example, registered as
`fbb-projection`. It never moves the `@champion` alias (the Phase 4 backtest decides). Input: feature-table rows;
output per row: `p_play`, the mean line given he plays (minutes and every count stat) and
`minutes_p10` / `_p50` / `_p90`. A model with the P(plays) fallback (v3 on) also needs the meta columns
`stint_game_no`, `extended` and `head_eligible`; the guard checks them.

**Build full seasons, then subset dates.** Run `features.build` on every game since last season's opener and take
the dates to score from its output. A build on a date-filtered slice of the box scores restarts every
season-to-date column at the slice (the make% inputs go to 0, so make% silently falls back to the prior).
The pyfunc checks every input (`check_serving_input`) and raises instead of predicting when: a tree feature or make%
input is missing, or the frame has catalog features the model wasn't fit on (direct calls only: a loaded model's
signature drops extra columns first, so a scorer checks the model's `feature_version` tag itself); the make% inputs disagree with the
same row's season rates and minutes (zero-filled or from another build); or a team has played fewer games than
0.45 per day since opening night minus 5 (the slice; every full build 2022-27 clears it by at least 1.9 games; on real
2025 and 2027 builds, slices that drop 2-3 weeks or more tripped on every date and ones that drop about a week
didn't). Tests: `tests/test_ml_pyfunc.py`.

#### Decision-level backtest: `python -m fbb.ml.backtest`

Replays the league's real matchups of a season: at each week's start and mid-week, both teams' rest of the week is
simulated (`analysis/lineup.py`'s model, the same random numbers for both arms) with v0's inputs and with the
model's, and P(win each category) and P(win the week) are scored against the real results. Inputs are built as of
the decision day: `features.build` on box scores before that day plus a placeholder game, then one row per remaining
game with that game's schedule and opponent (`asof_build`, `game_rows`). A player's team is his last box-score team
(there is no dated roster history). Logged to the MLflow experiment `backtests`; decisions are saved to
`data/ml/backtest/` (git-ignored).

```bash
python -m fbb.ml.backtest --season 2025 --model-uri runs:/<run id>/model   # a logged model vs v0
python -m fbb.ml.backtest --season 2025 --version 3                         # a registered version
python -m fbb.ml.backtest --season 2025 --version 3 --no-log --limit 6      # quick look, first 6 matchups
```

The gate for `@champion`: the 95% upper bound (matchup-cluster bootstrap) of the mean Brier score over the 9
P(win category) values, model minus v0, at most +0.009; the P(win week) Brier difference at most +0.01; and held-out
deviance better than the v0 bar (CI upper bound below 0). Then the owner decides. Both test-season checks run once
per finalist, with fixed settings:

```bash
python -m fbb.ml.models final-test --version 3    # deviance vs the v0 bar on the test season (experiment projections)
python -m fbb.ml.backtest --final --version 3     # the backtest on the test season + the category gate (backtests)
```

Both refuse to run unless the checkout is clean (no tracked change anywhere, no untracked file under `src/`,
`tests/`, `sql/` or `analysis/`), the model version was logged from the current commit (its
`git_sha` tag equals HEAD, from a clean tree) on the current feature version (v7), and no finished run of that version exists yet; a crashed run can be
rerun. Tests: `tests/test_ml_backtest.py`, `tests/test_ml_pyfunc.py`.

#### Breakout alerts: `python -m fbb.ml.breakout`

Which free agents are about to get a bigger role? A breakout = over the next 28 days, 8+ games, minutes up 4+ on the
season average, and per-game 9-category value at or above last season's 130th player. A logistic regression on five
inputs (value and minutes over the last five games and the season, games played) scores every player on no roster with
5+ games and one in the last week. Trained on 15,765 free agent × Monday rows from 2021-22 to 2025-26; tested on the
last three seasons, each by a model fit on earlier ones only:

| Top 10 each Monday, ranked by | Broke out | 2023-24 | 2024-25 | 2025-26 |
|---|---|---|---|---|
| the model | 15.6% | 15.0% | 15.0% | 16.9% |
| value over the last 5 games | 12.9% | 10.6% | 10.0% | 18.1% |
| season value | 7.3% | 8.1% | 6.2% | 7.5% |
| random free agent | 3.7% | | | |

Over every free agent in those three seasons, not only the top 10 (log loss and Brier: lower is better):

| | AUC | Log loss | Brier |
|---|---|---|---|
| the model | 0.759 | 0.1427 | 0.0344 |
| a model on last-5 value alone | 0.731 | 0.1480 | 0.0351 |
| the average breakout rate for everyone | – | 0.1598 | 0.0360 |

The model's lead over last-5 value is 2.7 points (95% interval 0.6 to 5.2) but not in every season, and 30% of its picks were worth a roster
spot with or without more minutes. The ranking was picked from about seven, so the dashboard grades the live lists too
(Model health). `fbb.refresh` scores the day's list into `ml.breakout_alerts` (a failure only warns); `--dry-run` prints
it (nothing is scored in the season's first 21 or last 28 days), `--lasting` checks who still mattered later, `--grade` prints the track record, `--fit` refits and logs the metrics,
model, training rows and test predictions to MLflow (`fbb-breakout`). Display only: no lineup or
waiver tool reads it.

Age isn't an input, because young players on past lists didn't break out more often. They did matter for longer: two
seasons later, 29% of the listed players aged 25 or younger were among the 156 best, against 17% at 26 to 28 and 6% at 29
or older (2021-22 to 2023-24; 119, 58 and 69 players). So the Breakouts tab shows each player's 5-year value rank next to
his chance, and lists the free agents with the most long-term value separately. On 16 past dates, 34% of the 53 players that list
would have shown were among the 156 best the season after, against 12% of the other 691 free agents (`analysis/dynasty_backtest.py`).

#### Serving the champion: `python -m fbb.ml.score`

```bash
python -m fbb.ml.score                 # as of today: 21 days of games -> ml.player_projections
python -m fbb.ml.score --dry-run       # the same rows to data/ml/projections/, no database write
python -m fbb.ml.score --compare       # served projections vs actuals on finished dates, model vs v0 (MLflow)
python -m fbb.ml.score --weekly        # each finished fantasy week's comparison, logged to MLflow once
```

`python -m fbb.refresh` runs it after the build for the current season (owner role; `--skip-score` skips it; a
failure only warns, and `fbb.validate` warns when the table is older than 36 hours or misses a team playing
today). Rows are built as of the morning of the as-of day with the backtest's builder: box scores before that day,
then one row per player × scheduled game (`core.team_schedule`) with that game's schedule and opponent. It loads
`models:/fbb-projection@champion`, refuses a champion whose `feature_version` tag differs from the code's, predicts
through the pyfunc guard, and writes the v0 bar's projections for the same rows (`model_version = 'v0'`), so the
live comparison is a query. `--compare` scores both against `core.player_games` (P(plays) log loss / Brier,
minutes MAE, Poisson deviance per stat) and logs a run in `backtests` (tag `kind=live`).
`fbb.refresh` also runs `--weekly`: one `kind=live` run per finished fantasy week (tag `window=week N`), the same windows
and numbers as the technical details on the dashboard's Model health tab (`analysis/model_health.py`), logged once a box score dated after the
week's last game day exists; logged weeks are skipped and missed ones catch up. When the champion changed in a range,
only the newest champion's days are compared.
A write as of a day before today (ET) or before the table's newest `asof_date` is refused (served history stays as served); if the v0 bar can't be built (no local feature table), only the champion's rows are written.
Known gaps: `--days` beyond the published schedule just yields fewer dates, and a player traded since his last game is projected on his old team until he plays for the new one (the team comes from his last box score).
Tests: `tests/test_ml_score.py`, `tests/test_lineup.py`, `tests/test_daily_lineup.py`.

#### P(plays) and injury tags: `python -m fbb.ml.tag_calibration`

```bash
python -m fbb.ml.tag_calibration           # refit on every clean snapshot day, cross-validate, log to `availability`
python -m fbb.ml.tag_calibration --no-log
```

The model's P(plays) never sees ESPN's injury tag, which the lineup tools read live. So `fbb.ml.projections.combine_p_play`
maps the two to one P(plays) for a game today and one for later games. A tag says most about today's game: a starter
the model had at 0.95 played 98% on the tag's day and 91% three or more days later.

The fit table takes each snapshot day in `raw.espn_injury_daily` whose tags were all captured before that day's first
tip-off. For it, the champion's rows as of that morning (`fbb.ml.score.projection_rows`) for the next 7 days of games
are joined to the day's first tag and to whether he played. Rows of waived or traded players and games not played
yet are dropped.

The fits:
- ACTIVE: a logistic fit on logit P(plays), projected minutes / 10, their product and a same-day indicator.
- OUT on later days: a logistic fit on logit P(plays). OUT today stays 0.
- DAY_TO_DAY: keeps min(P, 65%), which beat a fit out of fold.

Both arms are scored out of fold against the old rule (the model's P as is), holding out one game date at a time: a
game is in the table once per snapshot day that covers it, so holding out snapshot days would let the fit see its
outcome. The 2026-12-22 fit used 5 snapshot days (games 11-16 to 12-21, 3,198 ACTIVE rows):
- Same-day rows with 15+ projected minutes, today's games for rotation players: log loss 0.1607 vs 0.1778. The gain
  holds with whole players held out too (-0.017, 95% CI -0.028 to -0.006).
- All ACTIVE and DAY_TO_DAY rows: log loss 0.3570 vs 0.3632, better on 4 of 5 snapshot days, but within noise with
  players held out too (95% CI -0.015 to +0.002). Rotation players come out about even on later days.
- OUT on later days: Brier 0.125 vs 0.146 for 0.

A refit ships by copying its coefficients into `projections.ACTIVE_COEF` / `OUT_LATER_COEF`, with its run id. Tests:
`tests/test_ml_tag_calibration.py`.

### Notebooks

| Notebook | What it answers |
|---|---|
| `bench_losses.ipynb` | Weeks lost because of benched players who could legally have started |
| `losers.ipynb` | Quick look at the bench-losses query |
| `trade_market.ipynb` | Trades that raise my playoff odds and that the other manager would plausibly accept |
| `siakam_trade.ipynb` | Fact-checks on my roster, and whether to trade Pascal Siakam to fix FT% |
| `position_market.ipynb` | By position: who would crack my top 10 in build value (`zT`), plotted against 9-cat value (`z9`) |
| `lineup.ipynb` | Who to start on a given day to win this week's matchup, with charts of each category, lineup and player |
