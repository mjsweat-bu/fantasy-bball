# fantasy-bball

ESPN fantasy basketball league + NBA box scores → Postgres (Neon) → SQL models → analysis.
Public repo that doubles as a portfolio: keep secrets, connection strings and private plans out of it.

## Workflow
- Every change goes on a branch and through a PR; never commit to `main` (it's protected).
  The owner merges. At the start of a session: `git checkout main && git pull`.
- Python runs from the venv: `.venv\Scripts\python ...` on Windows, `.venv/bin/python ...` elsewhere.
  A bare `python` gives "No module named fbb". In a git worktree the venv's `fbb` is the main folder's: set
  `PYTHONPATH=src` to run the worktree's own code (pytest does it by itself).
- Everything has to run on Windows too (CI tests Linux and Windows): pass `encoding="utf-8"` when you read or write
  text, don't use `%-d` or `%-I` in dates, build paths with `pathlib`. `tests/test_windows.py` checks the first two.
- Cloud sessions install the slim set: `python3 -m venv .venv && .venv/bin/pip install -r requirements-analysis.txt`
  (the environment's setup script does this). Pins must match `requirements.txt`; when you bump a
  version in one, bump it in the other (`tests/test_requirements.py` fails otherwise).
- Tests: `python -m pytest` (offline, no database needed; ~4 min on a 2-core laptop). New logic gets a test
  before any push. The slim install skips the ~100 model/scoring tests (no scikit-learn or mlflow); CI runs them.
- Keep answers short and lead with the result.
- Cloud sessions push to `claude/*` branches: open a PR or delete them, don't leave fixes stranded there.

## Where things live
- `analysis/`: models behind the CLI and the dashboard: `lineup.py` (day simulation), `daily_lineup.py`
  (week plan + waivers), `trade_eval.py` (z-scores, aging, dynasty, league sim), `trade_values.py`
  (Trade page payload), `similar_players.py` (its lookalikes), `league_state.py` (League page payload),
  `dynasty.py` (franchise players, trade pieces, what a drop costs later: shared by Roster, Start/sit, Trade and Breakouts;
  `dynasty_backtest.py` checks its values on past seasons),
  `roster_report.py` (Roster tab: tags and moves; `roster_backtest.py` replays it on past seasons).
- `dashboard/`: endpoint map in the docstring at the top of `api/app.py`; panels and hosting in
  `dashboard/README.md`; one component per panel in `web/src/components/`.
  Tabs are `TABS` in `App.tsx`: Model health always stays last, and every model on the site gets a check there.
- `src/fbb/ml/`: the learned projection models (features, v0 baseline, models, evaluate, MLflow
  tracking); method in the README's "Experiment tracking"; the fbb-modeler agent works there.
- `sql/build/` rebuilds tables, `sql/analysis/` holds read-only queries, `notebooks/` one-off studies.
- Read the docstring or README for the area you touch instead of opening whole files to orient.

## Database
- Hosted on Neon. `DATABASE_URL` in `.env` (git-ignored) selects it; never print, log or commit it.
  Without it, code falls back to local Docker Postgres (`POSTGRES_*`, `docker compose up -d`).
- Roles: the owner role (read/write) is only for `fbb.refresh`. Analysis machines and cloud
  sessions use the read-only `analyst` role.
- **Analysis is read-only.** Never run INSERT/UPDATE/DELETE/DDL unless the owner asks.
- Read with `fbb.db.read_sql(sql)` / `read_query("file.sql", **params)`, not
  `pd.read_sql(sql, engine)`. They switch to Neon's HTTPS endpoint where port 5432 is blocked
  (Claude cloud sessions); `FBB_DB_TRANSPORT=tcp|http|auto` overrides.
- Pipeline: `raw.*` (JSON from ESPN / stats.nba.com, filled by `src/fbb/ingest*.py`, never rebuilt)
  → `sql/build/NN_*.sql` rebuild `core.*` and `ref.*` on every `python -m fbb.refresh`
  → `python -m fbb.ml.score` writes `ml.player_projections` (scored, not rebuilt; `11_ml_projections.sql`
  only creates the table), then `python -m fbb.ml.breakout` adds the day's `ml.breakout_alerts` → `src/fbb/validate.py` checks run at the end. Ad-hoc queries live in `sql/analysis/`.
- Table grains: README "Tables". Raw JSON paths and join keys: `docs/data_contracts.md`.

## League rules (2027 season)
- "BALL DONT LIE HOE": 12 teams, H2H most categories, 17 regular-season weeks, 6-team playoffs,
  traditional waivers (no FAAB budget), one add a day. The owner's team is `team_id = 4` (the dashboard shows teams by owner).
- **It's a dynasty league: up to 16 players a team carry over, the summer draft is rookies only (anyone not kept is a free
  agent after it) and draft picks are traded often. Weigh value beyond this season in any advice.** Drops and streaming are normal, but
  never suggest them for a franchise player (a proven one like Jaylen Brown), even in a slump: suggest a trade. Hold players
  with some later value as trade pieces. The rule lives in `analysis/dynasty.py`: anything that suggests drops or pickups reads it.
- 9 categories: PTS REB AST 3PM STL BLK FG% FT% TO (TO: lower is better).
- Daily lineup: PG SG SF PF C UT UT; 9 bench (BE), 2 IR. Only a player tagged out can use an IR slot, and one who is
  healthy again blocks every add until he's moved off it. Look for an open spot or IR slot before suggesting a drop.
- Trades close 2027-02-15 at noon ET, the first day of the playoffs, and reopen in the summer: in between, suggest holding.
- In code: `src/fbb/league.py` holds `TEAM_ID`, `SLOTS`, the display `CATS` and `PLAY_PROB` (chance a
  tagged player plays). Import them from there; don't redefine them in a script.
- Seasons are named by the year they end: 2026-27 = `2027` (`config.current_season()`).

## Query gotchas
- FG%/FT%: sum makes and attempts, then divide. Never average percentages.
- Names: `core.players` / `core.rosters` / `core.player_days` use `player_name` (not `full_name`).
- Team abbreviations: ESPN tables (`core.players`, `core.team_schedule`) use PHL / PHO;
  `core.player_games` (stats.nba.com) uses PHI / PHX (`core.nba_team_abbrev()` converts).
- Stat names differ by source: ESPN `stats` jsonb keys are `'PTS'`, `'3PM'`, `'TO'`, `'FGM'`...
  (`stats->>'3PM'`); NBA columns are lowercase `pts`, `fg3m`, `tov`, `fgm`.
- ESPN ↔ NBA player ids: join through `ref.player_xwalk` (`espn_player_id`, `nba_player_id`);
  hand fixes go in `ref.player_xwalk_manual`.
- `scoring_period` is a fantasy day, not a date; `matchup_period` is a fantasy week. Weeks are not
  always 7 days (short opening week, 2-week playoff rounds). Never derive a week from a weekday.
- `core.team_schedule` lists every game twice (once per team); don't double-count games. Postponed games
  stay listed under their first date (`postponed` is true): count and space games with `NOT postponed`.
- `core.player_days` is team × player × day: bench days are rows too (`lineup_slot = 'BE'`);
  filter on `is_starter` / `played` for stats that counted.
