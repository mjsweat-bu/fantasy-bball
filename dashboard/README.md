# Start/sit dashboard

An interactive page for one question: **who should I start to win this week's matchup?**
It puts the project's two lineup models behind a small API and a React front end.

| Panel | What it shows | Source |
|---|---|---|
| Team picker | Any team in the league, against its own opponent. The choice is kept in the link (`?team=7`), so each manager can bookmark their own view | `core.teams` |
| Day picker | Every NBA game day of this week and the next two, with how many of your healthy players play | database |
| Start on … | Chance to win the week, the recommended lineup by slot, the moves to make on ESPN, locks and toss-ups | `analysis/lineup.py` (simulation, live ESPN) |
| Category odds | Projected week totals for you and the opponent, P(win) per category, which ones swing | same simulation |
| Players with a game | Projected line per player, and a **what-if**: set a player's chance of playing (late injury news), re-run | same simulation |
| What each start is worth | P(win week) with each player starting minus without him | same simulation |
| Lineups compared | Recommended vs. best-on-paper vs. as set on ESPN vs. nobody, paired on the same simulated weeks | same simulation |
| Team fit | How well each player has fit your build lately: the sum of per-game z-scores in the categories you pick (preset: PTS, AST, 3PM, STL, FT%), over the last 5 / 10 / 15 games vs the season, by category, and against **replacement level** (players ranked 157-180). Flags drop candidates | `analysis/trade_eval.py` z-score model on `core.player_games` |
| Recent form | Game-by-game chart (last 10 / 15 / season) with a 5-game average and the season line; roster ranked by last 5 vs season. The **FIT** tab charts team fit game by game | `core.player_games` |
| Week schedule | Roster × game days: opponents, back-to-backs, open slots. Click a day to simulate it | `core.team_schedule` |
| Waiver wire | Free agents whose add/drop raises P(win week) most, and on which day | `analysis/daily_lineup.py` |

Everything is read-only: it never changes your ESPN lineup or the database.

## Run it

Needs the project's Python setup (`.env`, `.api.env`, `pip install -r requirements.txt`) and Node 20.19+.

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
- Run locally, the API binds to localhost and uses the credentials in `.env` / `.api.env`, with no
  password. Anything reachable from a network must set `DASHBOARD_PASSWORD` (the Docker image refuses
  to start without it).
- Rosters in the schedule grid and the game logs come from the database, so run `python -m fbb.refresh`
  first for today's numbers. The simulation and the waiver wire read ESPN live.

## Hosting (free): Hugging Face Space

The dashboard runs as a Docker Space (free tier: 2 CPUs, 16 GB, sleeps after 48 hours without
visitors and wakes on the next visit in about a minute). Every push to `main` runs the tests and,
if they pass, `.github/workflows/dashboard.yml` copies only the files `dashboard/Dockerfile` needs
to the Space, which rebuilds itself. A shared password guards all the data.

One-time setup:

1. **Space:** on huggingface.co, New → Space. Name it (e.g. `fbb-dashboard`), SDK **Docker**
   (blank template), hardware **CPU basic (free)**, visibility **Public** (the page is password-
   protected; a private Space would make your friends sign in to Hugging Face).
2. **Space secrets** (Space → Settings → Variables and secrets → New secret):
   - `DASHBOARD_PASSWORD`: the password you give your friends
   - `DATABASE_URL`: a **read-only** connection string (the `analyst` role) to the **Neon** database,
     never the owner role. The Space can't reach a local Docker database, so Neon has to be the one
     `python -m fbb.refresh` keeps current.
   - `ESPN_LEAGUE_ID`, `ESPN_S2`, `ESPN_SWID`: the values in your `.api.env`. The ESPN cookies
     expire every few months; update them here when the page says ESPN returned 401.
3. **Token:** huggingface.co → Settings → Access Tokens → New token, type **Write** (or fine-grained
   with write access to that Space only).
4. **GitHub** (repo → Settings → Secrets and variables → Actions): secret `HF_TOKEN` = that token;
   variable `HF_SPACE` = `<your-hf-username>/<space-name>`.
5. Re-run the latest **dashboard** workflow on `main` (Actions tab → dashboard → Run workflow), or
   merge anything. The Space builds in ~5 minutes; then share `https://<user>-<space>.hf.space`.

Test the image locally first, if you like (Docker Desktop):

```bash
docker build -f dashboard/Dockerfile -t fbb-dashboard .
docker run --rm -p 7860:7860 --env-file .env --env-file .api.env -e DASHBOARD_PASSWORD=test fbb-dashboard
# open http://127.0.0.1:7860, password "test"
```

## Team fit, in detail

The same value model as the trade evaluator (`trade_eval.zscore_season`), applied to single games:

- **Per-game z** in each category = (stat − pool mean) / pool sd, where the pool is this season's top 156
  players by 9-cat value. TO counts negative. FG% and FT% are scored as makes above the league rate on the
  player's attempts, so a 1-for-1 night barely registers and a 10-for-25 night costs you.
- **Fit** = the sum over the categories you build for (`zT`). z-scores are linear, so a window's fit
  (mean of its games) equals the fit of that window's average line, the same number trade_eval would give.
- **Replacement level** = the average season fit of the players ranked 157-180 by that fit, roughly the
  best free agents. The verdict: *below replacement* (a free agent likely fits better: drop candidate),
  *watch* (within 1.5 of it, or recent fit 2+ below his season fit), *fits*. Injured players are labeled,
  never flagged: their fit is from before the injury.
- The category choice is saved per team in the browser. Fit says nothing about position: a center who
  fits badly may still be your only C, so check the lineup panel before dropping him.

## Layout

```
dashboard/
  Dockerfile          the hosted image (API + built page, port 7860)
  requirements.txt    the image's pinned Python packages
  space/README.md     the Hugging Face Space card (settings in its front matter)
  api/app.py          FastAPI: /api/teams, /api/lineup, /api/waivers, /api/schedule, /api/form (each takes ?team=),
                      /api/zscores (the z-score pool for team fit), /api/login + /api/health (password)
  web/                Vite + React + TypeScript + Recharts
    src/App.tsx       state, data loading, layout
    src/zfit.ts       per-game z, fit, replacement level
    src/components/   one file per panel
.github/workflows/dashboard.yml   tests on every PR; deploy to the Space on main
sql/analysis/dashboard_schedule.sql, dashboard_form.sql, dashboard_player_seasons.sql   the database queries
```
