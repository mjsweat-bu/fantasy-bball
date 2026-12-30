# Start/sit dashboard

An interactive page for one question: **who should I start to win this week's matchup?**
It puts the project's two lineup models behind a small API and a React front end.

| Panel | What it shows | Source |
|---|---|---|
| Team picker | Any team in the league, against its own opponent. The choice is kept in the link (`?team=7`), so each manager can bookmark their own view | `core.teams` |
| Day picker | Every NBA game day of this week and the next two, with how many of your healthy players play | database |
| Start on … | Chance to win the week, the recommended lineup by slot, the moves to make on ESPN, locks and toss-ups. Starters whose game has already tipped keep their slots (shown as locked; ESPN won't move them), and the lineup fills only the slots left. **Why these players:** a "Playing for" row names the categories whose P(win) the lineup moves by 2+ pts vs. your ESPN lineup (or vs. starting nobody when they match), green for gains and red for what it gives up (numbers on hover); each starter shows his top two categories; a collapsed "Why these players?" lists, for every starter and bench player, who would start instead, the change in P(win week) and in each category. A small label says which player lines were used: "Projections: model v3" (served ML projections, the default) or "Projections: blend (fallback: reason)" when `ml.player_projections` is missing, empty or stale (hover for players without a model line) | `analysis/lineup.py` (simulation, live ESPN); lines from `src/fbb/ml/projections.py` or the ESPN blend |
| Category odds | Projected week totals for you and the opponent, P(win) per category, which ones swing | same simulation |
| Players with a game | Projected line per player, and a **what-if**: set a player's chance of playing (late injury news), re-run | same simulation |
| What each start is worth | P(win week) with each player starting minus without him | same simulation |
| Lineups compared | Recommended vs. best-on-paper vs. as set on ESPN vs. nobody, paired on the same simulated weeks | same simulation |
| Team fit | How well each player has fit your build lately: the sum of per-game z-scores in the categories you pick (preset: PTS, AST, 3PM, STL, FT%), over the last 5 / 10 / 15 games vs the season, by category, and against **replacement level** (players ranked 157-180). Names who is below it (recent fit only: whom to drop is the Roster tab's job) | `analysis/trade_eval.py` z-score model on `core.player_games` |
| Recent form | Game-by-game chart (last 10 / 15 / season) with a 5-game average and the season line; roster ranked by last 5 vs season. The **FIT** tab charts team fit game by game | `core.player_games` |
| Week schedule | Roster × game days: opponents, back-to-backs, open slots. Click a day to simulate it | `core.team_schedule` |
| Waiver wire | Free agents whose add/drop raises P(win week) most, and on which day. Uses an open roster spot first, or an open IR slot for a player who is out. Never offers a franchise player or a trade piece as the drop, and shows the value after this season a swap gives up | `analysis/daily_lineup.py`, `analysis/dynasty.py` |
| Welcome (first tab, `?view=welcome`; the site still opens on Start/sit) | For non-technical readers: what each model does, where it's used, how well it tested, how it's checked and what raises a warning, with a live status per model (the same reading as Model health, `web/src/modelStatus.ts`). Its text quotes test results and flag rules by hand: update `web/src/components/Welcome.tsx` when a model or a rule changes | `/api/model-health`, `/api/breakouts` |
| Roster (third tab, `?view=roster`) | Is each player worth his roster spot? Every player's 9-cat value over his **last 10, season, last season, career** (2018-19 on) and **projected**, all on this season's scale, and a tag: **Swap** (in the list of moves), **Stream** (rotate free agents through his spot), **Hold** (a free agent helps now, but not enough to pay for his future value: trade him), **Watch** (slumping, or a free agent is slightly better), **Keep**, **Injured** (on IR, or out with an IR slot open for him). **Moves to make** lists up to 3 swaps, one a day (the league's add limit), each counted on top of the ones before it, and at most one spot to stream on the days after them, with the chance to win each category as is and after. A move is judged by expected category wins against your next opponents (up to 3 matchups, day-by-day best lineups), so it depends on what your team lacks. It's a dynasty league (`analysis/dynasty.py`): **franchise players** (the top 60 by 5-year value, or on a roster in 70%+ of ESPN leagues) are never offered as a drop or a spot to stream, **trade pieces** (some value after this season; players 22 or younger have a minimum) are never streamed, any other swap has to make up for the future value it gives up (more as the season runs out), a player who is out goes to an open IR slot instead of being dropped, and players on waivers are never suggested. Once the league's trade deadline has passed, the page says to hold until trades reopen in the summer. Open a player for the reason, his best free agents with the categories they move, similar free agents, and similar players on other teams ("Try this trade" fills the Trade tab). As of the last database refresh, not live ESPN | `analysis/roster_report.py` on `ml.player_projections` (`sql/analysis/roster_report_*.sql`), `trade_eval.Model`, `similar_players.py`; tested by `analysis/roster_backtest.py` |
| Player map (fourth tab, `?view=map`) | Every player with 5+ games this season as a dot: 9-cat value (x) against value in your build (y, the Team fit categories), coloured by owner (your team orange, free agents blue, other teams grey). The dashed line is your 10th-best player by build value: anyone above it would crack your top 10. Filter by ESPN position (PG SG SF PF C, G = PG/SG, F = SF/PF) and owner (yours, other teams, free agents, one team). Hover a dot for his NBA team, positions, owner and per-game lines since 2021-22 / this season / last 15 / 5 / 3. Headshots are hotlinked in the browser for the hovered player only (NBA.com CDN by NBA id; ESPN's by ESPN id if that fails to load; else initials. NBA.com shows a grey silhouette for a player it has no photo of); nothing is downloaded or stored | `sql/analysis/dashboard_player_map.sql`, the Team fit z-scores, `core.rosters` |
| Trade (fifth tab, `?view=trade&partner=7&give=..&get=..&drop=..`, ESPN ids, so a trade can be shared) | Pick a partner and players to give and get (searchable lists of the two rosters, with headshots), with the league's trade deadline; roster spots are counted on the real rosters against the league's 18 (an injured player who can't be simulated still fills one, and a team with open spots absorbs incoming players first): over the limit, pick the drop (your cheapest player is offered: lineup value, build categories + 0.3 × the rest, plus his value after this season; franchise players last; draft picks aren't counted); fewer players than before, the best signed free agent fills the spot, as in trade_eval. Instantly: **category impact** on your team (per-category z change this season and on talent, totals for 9-cat and your build categories, the Team fit chips); **dynasty** value above replacement given vs received over 1 / 3 / 5 years, with or without the 0.85 discount, and per player by season; the **partner's view** from the trade-market notebook's acceptance model (their 9-cat change on talent and this season, 5-year value change, ESPN player rater change) with a "likely to accept?" read and its reasons. Seller vs buyer needs simulated playoff odds in both projections, so until the simulation runs with both (never on the static site) the buyer/bubble rule is used. **Simulate rest of season** (live app only, on click): the whole-league simulation as is vs the trade, projected talent or talent + this season's form, 300 seasons (500 at most): P(playoffs), P(title), final wins and category wins for you and the partner. About 30 s per projection the first time for a team and build, ~10 s for the next trade | `analysis/trade_values.py` on `trade_eval.Model` (`sql/analysis/dashboard_trade_players.sql`: owners, positions, injury tags, ESPN rater from `raw.espn_players`); math in `web/src/trade.ts`; simulation `trade_eval.League` |
| League (sixth tab, `?view=league`) | The state of the league, for every manager: headlines (hottest and coldest teams, luckiest and unluckiest, the closest matchup, your all-time record against this week's opponent); **this week**, every matchup as a card (both teams with manager, record and seed, the category score so far as of the last database refresh, a diverging bar per category for who leads and by how much, and the two managers' all-time record); **standings** with the category record, the **all-play** record (each week against all 11 others) and **luck** (wins minus all-play expected wins, charted lucky / unlucky); **category strength**, teams × 9 categories coloured by rank (strong and punted categories); **all-time by manager** (W-L-T, win %, category win % from 2021-22, playoff appearances, finals, titles, best finish, luck, 9-0 sweeps, playoff record; sortable) and a **finish-by-season** bump chart; a **head-to-head** matrix (hover or tap a cell); the **records book** (blowouts, photo finishes, longest win and losing streaks, best single weeks per category, best category seasons); **activity** (moves and trades, this season and all-time); weeks **lost to the bench**. The selected team is highlighted throughout | `analysis/league_state.py` on `sql/analysis/league_*.sql` |
| Breakouts (seventh tab, `?view=breakouts`) | The 10 free agents most likely to get a bigger role over the next 28 days: chance, **fit** (projected value in your build categories above replacement level, the Team fit chips), the categories he's projected to help, minutes and value (season → last 5), key teammates who are out. Each player's **long-term** rank (5-year value) and age sit next to the chance: young players don't break out more often, but they last. Sort by chance, fit or long-term value: the same 10 players, so no sort pulls in a long shot. The chance ignores your build and age. **Long-term pickups** below lists the 6 free agents with the most 5-year value, whatever their next month looks like. Display only | `src/fbb/ml/breakout.py` on `ml.breakout_alerts` (`sql/analysis/dashboard_breakouts.sql`); fit from `analysis/similar_players.py` on the served projections; long-term value from `analysis/dynasty.py` |
| Model health (always the last tab, `?view=model`) | A status line per model (projections, breakout alerts, Similar players), then the details. **Breakout alerts:** one list a week, graded after its 28 days: how many of the 10 broke out vs the number expected and vs the best last-5 lines; lists still running show how many are on pace; the flag goes up under half the expected breakouts over 8+ lists. **Similar players:** each week's lookalikes against the next 28 days of box scores, vs players at the same position; the flag goes up under 0.45, or no better than position, two weeks running (past seasons averaged 0.57, lowest week 0.48). **Player projections:** are they closer to the real results than the old formula (the v0 baseline blend)? Written for readers without statistics: a one-line verdict, percent less error with a likely range (95%, bootstrap over dates and players), next to the same number from the season the model was tested on (same part of the season, same players; `TESTED`); then a row per prediction (who will play, minutes, the nine categories) and per fantasy week, each called better, too close to call or worse. These count players projected for 15+ minutes only: the error measure blows up when a projection is near zero, so a few deep-bench games could decide a week. The raw metrics for every player (P(plays) Brier and log loss, minutes MAE, Poisson deviance per stat, model vs v0) are in the "Technical details" fold-out. The **warning light** (retrain flag) comes on when the model loses to v0 on Brier or minutes MAE in each of the last 2 complete weeks (partial weeks don't count); it also comes on, after 2 complete weeks, when the whole likely range over the version's live games this season is worse than v0. Under 3 days of games there is no range and no verdict. Live data starts with 2026-12-19 games | `analysis/model_health.py`: `fbb.ml.score.compare_frame` on `ml.player_projections` vs `core.player_games` (`sql/analysis/model_health_*.sql`) |

Everything is read-only: it never changes your ESPN lineup or the database.

## Run it

Needs the project's Python setup (`.env`, `.api.env`, `pip install -r requirements.txt`) and Node 20.19+.
On Windows, run the commands on this page in Git Bash (it comes with Git) with `.venv/Scripts/python` in place of
`.venv/bin/python`.

```bash
# once, and after changing the front end
cd dashboard/web && npm install && npm run build && cd ../..

# then, from the repo root
.venv/bin/python -m uvicorn app:app --app-dir dashboard/api --port 8000
```

Open <http://127.0.0.1:8000>. The API serves the built page too, so that's the only process.

**Working on the front end:** run the same `uvicorn` command, and in a second terminal
`cd dashboard/web && npm run dev`, then open <http://127.0.0.1:5173> (hot reload; `/api` is proxied to :8000).

## Notes

- A simulation takes ~20–30 s on **Fast** (4,000 simulated weeks) and about a minute on **Accurate**
  (15,000). It tries every legal lineup of the players with a game, so the time grows with the slate.
  Results are cached for 5 minutes; **Refresh** clears the cache and reads ESPN again.
- Lineups within two standard errors of the best are statistically tied: their shared players are
  **locks**, the rest **toss-ups**. On Fast, toss-ups can swap between runs; use Accurate for close calls.
- The API binds to localhost and uses the credentials in `.env` / `.api.env`, with no password, so
  don't expose it to a network. It answers only requests addressed to `localhost` / `127.0.0.1`
  (`ALLOWED_HOSTS` in `api/app.py`), and serves only files inside `web/dist`. To share the dashboard, use the static site below.
- **Teams appear as their owners**, "First L." (initials for abbreviations), never by ESPN team name,
  abbreviation or display name. The API swaps the names in before anything is sent (`src/fbb/owners.py`),
  so the static site's data holds no team names either.
- Rosters in the schedule grid and the game logs come from the database, so run `python -m fbb.refresh`
  first for today's numbers. The simulation and the waiver wire read ESPN live.

## Hosting (free): static site on GitHub Pages

The public site is a pre-computed copy of the dashboard, not the live app. Three times a day (about
8:30 AM, 3 PM and 6:15 PM Eastern, October to April), on demand, and after every merge that touches the dashboard or the
models, `.github/workflows/dashboard-site.yml`:

0. on scheduled and manual runs, refreshes Neon first (job `refresh`, `requirements-refresh.txt`): ESPN
   (`python -m fbb.ingest`), stats.nba.com game logs, betting lines, the feature table the v0 bar is fit on,
   then `python -m fbb.refresh --skip-load` (rebuild, ML projections from `fbb-projection@champion`, data
   checks). stats.nba.com sometimes blocks cloud servers: then that step only warns and the projections use
   the box scores already loaded. The site is built even when the refresh fails or is skipped, from Neon as it is;
1. runs `dashboard/export_static.py`: every team's start/sit for the next 8 game days (4,000 simulated
   weeks each), the waiver search for those weeks, schedules, game logs, the team-fit pool, the trade values, the League page and Model health, as JSON
   in the runner's temp folder;
2. builds the page in static mode (`npm run build:static`), which reads `./data/` instead of the API;
3. encrypts each data file with the shared password (`scripts/encrypt-data.mjs`: gzip, then AES-256-GCM
   with a key from PBKDF2-SHA-256, 600,000 iterations) and checks nothing readable is left: every data file
   must be `{"iv", "ct"}` ciphertext, the manifest only its KDF settings, password check and update time.
   The refresh job's result goes into the (encrypted) `meta.json`, and the page says "data refresh failed"
   next to the update time when it failed (a push-triggered rebuild skips the refresh, so it can't tell);
4. publishes to GitHub Pages: `https://<github-user>.github.io/fantasy-bball/`. If one panel's data crashed, that panel shows an
   error, the rest is published, and the run then ends red (job `problems`), so GitHub emails the owner. A day with nothing
   to decide (every game under way, a playoff bye) is not a crash.

The files are public but unreadable without the password; the browser decrypts them after login and
remembers the key. Use a long password (a few random words): anyone can download the files and guess
offline, and the iterations only slow that down. Changing the password locks everyone out until they
enter the new one.

The site counts which tabs are opened each day, under a random browser id: [`visits/`](visits/README.md) has what is
stored, the setup and the report.

What the static site can't do: what-if re-runs, the Fast/Accurate switch and the trade simulation (no server). Days past
the 8 simulated are dimmed. Everything else is the same page.

One-time setup:

1. **Pages:** repo → Settings → Pages → Build and deployment → Source: **GitHub Actions**.
2. **Secrets** (repo → Settings → Secrets and variables → Actions → New repository secret):
   - `DASHBOARD_PASSWORD`: the password you give your league (10+ characters)
   - `DATABASE_URL`: a **read-only** connection string (the `analyst` role) to the **Neon** database,
     never the owner role. GitHub can't reach a local Docker database, so Neon has to be the one
     `python -m fbb.refresh` keeps current.
   - `ESPN_LEAGUE_ID`, `ESPN_S2`, `ESPN_SWID`: the values in your `.api.env`. The ESPN cookies
     expire every few months; update them here when a run fails with an ESPN 401.
   - `DATABASE_URL_OWNER`: the Neon **owner** connection string (`DATABASE_URL` in your `.env`), for the
     refresh job only. Leave it out to keep refreshing from your own computer; the site then builds from
     Neon as it is.
   - `MLFLOW_TRACKING_URI`, `MLFLOW_ARTIFACT_ROOT`, `NEON_S3_ENDPOINT_URL`, `NEON_S3_REGION`,
     `NEON_S3_ACCESS_KEY_ID`, `NEON_S3_SECRET_ACCESS_KEY`: the same values as your `.env`, so the refresh
     can load the champion model and re-score the projections. Without them the tables still refresh.
3. **First run:** Actions tab → **dashboard-site** → Run workflow. About 10 minutes; the link is in
   the run's **deploy** job.

GitHub pauses scheduled workflows in repos with no activity for 60 days; re-enable it from the Actions tab.

Try it locally (needs the API's `.env` / `.api.env`):

```bash
.venv/bin/python dashboard/export_static.py --out /tmp/fbb-plain --days 2 --sims 1000
cd dashboard/web && npm run build:static
DASHBOARD_PASSWORD=some-long-test-password node scripts/encrypt-data.mjs /tmp/fbb-plain dist/data
../../.venv/bin/python -m http.server 8090 --directory dist      # open http://127.0.0.1:8090
```

## Team fit, in detail

The same value model as the trade evaluator (`trade_eval.zscore_season`), applied to single games:

- **Per-game z** in each category = (stat − pool mean) / pool sd, where the pool is this season's top 156
  players by 9-cat value. TO counts negative. FG% and FT% are scored as makes above the league rate on the
  player's attempts, so a 1-for-1 night barely registers and a 10-for-25 night costs you.
- **Fit** = the sum over the categories you build for (`zT`). z-scores are linear, so a window's fit
  (mean of its games) equals the fit of that window's average line, the same number trade_eval would give.
- **Replacement level** = the average season fit of the players ranked 157-180 by that fit, roughly the
  best free agents. The verdict: *below replacement* (a free agent may fit better right now; it isn't advice to drop him),
  *watch* (within 1.5 of it, or recent fit 2+ below his season fit), *fits*. Injured players are labeled,
  never flagged: their fit is from before the injury.
- The category choice is saved per team in the browser. Fit says nothing about position: a center who
  fits badly may still be your only C, so check the lineup panel before dropping him. It also ignores long-term value: see Roster.

## Trade, in detail

The page does trade_eval's arithmetic in the browser on `/api/trade-values` (one league-wide file, ~700 KB), so it works on the static site:

- **Values.** `trade_eval.Model` on fresh season lines (`trade_eval.load_player_seasons`: earlier seasons and ages
  from `data/nba_player_seasons.csv`, this season from `core.player_games`, DNPs excluded; a handful of new players
  with no age anywhere are left out). Per player: this season's z by category (5+ games), talent z
  (`Model.talent`), and five projected seasons of z by category with the expected share of games
  (`Model.projection`, what `Model.dynasty` sums). The file also carries this season's whole z pool, so the page finds
  replacement level (players ranked 157-180) for any set of categories, as trade_eval does.
- **Similar players** (`analysis/similar_players.py`, the file's `similar` key). Pick a player (or the first one in the
  trade) and see who has the same category shape: the correlation of the nine z-scores, from the served projections
  averaged over each player's upcoming games. Shape ignores size, so a cheaper player can match a star; "Cheaper only"
  keeps matches 25+ places lower by projected value. Matches need 0.75 or better, 15+ projected minutes and a top-220
  value; under that the page says "no close match". "Try this trade" puts the match in "You get". Tested on
  box-score averages of 2023-24 to 2025-26 (no projections, no cutoff): the 5 nearest players to each top-50 star at
  mid-season matched his second-half shape at 0.53-0.63, all cheaper players at about -0.1.
- **Check.** For Boozer + J. Brown for T. Young + Harden + D. Brooks, the page's 1/3/5-year totals (both discounts,
  9-cat and build) equal `python analysis/trade_eval.py ... --targets PTS AST STL FG3M FT` to every printed decimal.
- The Team fit pool (`/api/zscores`) counts DNP rows as games and the Trade values don't, so a player's season z can
  differ between the two pages by a hair.
- **Ages cache.** The values need `data/nba_player_seasons.csv` to cover the last 8 seasons. When it doesn't (each new
  season), the API answers 409 and the static export writes `trade_values.json` as an error the page shows, instead of
  calling stats.nba.com: run `python analysis/trade_eval.py --refresh-ages ...` and commit the CSV.
- **Acceptance** (notebooks/trade_market.ipynb): a seller (simulated playoff odds under 10% in both projections) accepts if his 5-year
  9-cat value (0.85 discount) doesn't fall and ESPN's rater doesn't drop more than 0.5; a buyer/bubble team also needs
  rest-of-season 9-cat talent value ≥ 0, at most 1.0 of 5-year loss, and no more than 2 points of simulated playoff odds lost.

## League, in detail

One league-wide payload (`/api/league`, ~51 KB as served, ~11 KB encrypted as `league.json`), built by `analysis/league_state.py`:

- **Managers, not teams.** Team ids and names change between seasons, so each season's team is mapped to its primary owner
  (`core.team_owners.is_primary` → `core.members.display_name`). Co-owners are shown with the team but share its record.
  Managers who left stay in the all-time tables, marked *former*; a team with no owner would get a placeholder of its own.
- **Which games count.** Never byes, nor games where neither side had any stats (2019-20's weeks after the NBA shutdown,
  scored 0-0, and one 0-0-9 week in 2025-26), though ESPN gave those results. So all-time W-L can differ from adding up
  ESPN's season records by those games.
  - W-L records, head-to-head, luck and the playoff record: regular-season and winners-bracket playoff games only, not
    consolation games. The bracket is rebuilt from the seeds (`core.matchups` has no playoff tier for these seasons): the
    seeded teams start alive, a playoff loss knocks a team out, and a tied playoff game sends the better seed through.
  - Streaks and bench losses: every game played, consolation games included (a game lost is a game lost).
- **Formats.** 2019-20 and 2020-21 were points leagues: W-L spans every season, category numbers start in 2021-22.
- **Titles, finals, best finish** are ESPN's final rank. 2019-20's playoffs weren't played (every playoff game void), so its
  final ranks just follow the seeds: its title still counts (marked *), but the season adds nothing to playoff appearances,
  finals or best finish.
- **All-play** scores each finished week against all 11 other teams (more categories won = a win); luck = actual wins (ties half)
  minus all-play expected wins. **Category strength**: finished weeks, counting categories per week, FG% / FT% from total makes
  and attempts, TO fewest first.
- **Records.** Streaks run across seasons; *active* only for a manager still in the league. Best single weeks use regular-season 7-day weeks only (ESPN's days per matchup
  period), so the short opening week and two-week weeks don't count. Photo finishes: wins by one category, ranked by how thin
  the closest category the winner took was.
- **Bench** (`league_bench_weeks.sql`): `bench_losses.sql`'s method per team-week, one season per query (about a second each;
  the all-seasons query takes minutes); the two agree team by team. A week lost to the bench: lost, but won with the benched
  players who played filling the slots of starters who didn't (best first; ties broken by player id). Every game played
  counts, consolation games included; games with no stats don't. Positions are ignored, so a few swaps may not have been legal.
- **Activity** is ESPN's season counters (adds, trades; a trade counts for both teams). The league uses waiver order, not bids, so
  the FAAB column only appears if that changes. Draft picks aren't used: the drafts are entered offline (no bids; most picks are keepers).

## Layout

```
dashboard/
  requirements.txt    the dashboard's pinned Python packages (used by the GitHub Actions)
  export_static.py    pre-computes the static site's data
  api/app.py          FastAPI: /api/teams, /api/lineup, /api/waivers, /api/schedule, /api/form (each takes ?team=),
                      /api/lineup and /api/waivers also take ?proj=model|blend (default model, falls back to the blend;
                      the payload's proj_source says which was used and why),
                      /api/zscores (the z-score pool for team fit),
                      /api/roster (per team), /api/player-map, /api/trade-values, /api/league, /api/model-health, /api/breakouts (league-wide; ?team= is checked but doesn't change them, so the static site has one file each),
                      POST /api/trade-sim (rest-of-season simulation of one trade; live app only)
  web/                Vite + React + TypeScript + Recharts
    src/App.tsx       state, data loading, layout
    src/zfit.ts       per-game z, fit, replacement level
    src/modelStatus.ts   each model's status from the live checks, shared by Welcome and Model health
    src/trade.ts      the Trade page's math: trade_eval's values, VAR for any categories, the acceptance model
    src/league.ts     the League page's helpers: head-to-head from either side, category leads, heatmap colours
    src/staticData.ts static mode: API URL -> encrypted file, decryption
    scripts/encrypt-data.mjs   encrypts the exported data for the site
    src/components/   one file per panel
.github/workflows/tests.yml            tests + page builds on every PR and push
.github/workflows/dashboard-site.yml   the static site: pre-compute, encrypt, publish to Pages
sql/analysis/dashboard_schedule.sql, dashboard_form.sql, dashboard_player_seasons.sql,
  dashboard_player_map.sql, dashboard_trade_players.sql, dashboard_breakouts.sql,
  roster_report_players.sql, roster_report_weeks.sql,
  league_seasons.sql, league_teams.sql, league_matchups.sql, league_categories.sql, league_bench_weeks.sql,
  model_health_projections.sql, model_health_actuals.sql, model_health_weeks.sql   the database queries
analysis/trade_values.py   the Trade page's per-player values (trade_eval.Model) and its rest-of-season simulation
analysis/similar_players.py   the Trade page's lookalikes by category shape, from the served projections
analysis/dynasty.py   who is a franchise player and what a drop costs later: Roster, Waiver wire, Trade and Breakouts read it (dynasty_backtest.py checks its values on past seasons)
analysis/roster_report.py   the Roster tab: value by window, tags, the moves to make (roster_backtest.py replays them on past seasons)
analysis/similar_health.py   Model health's weekly check that those lookalikes stay alike (--log: past-season checks to MLflow, fbb-similar)
analysis/league_state.py   the League page: managers across seasons, the playoff bracket, all-play, streaks, head-to-head, records
analysis/model_health.py   the Model health page: served projections vs box scores, the plain scorecard (percent less error than v0, --tested VERSION for the test season's) and the metrics per fantasy week, the retrain flag
```
