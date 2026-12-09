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
- The API binds to localhost and uses the credentials in `.env` / `.api.env`. Don't expose it to a network.
- Rosters in the schedule grid and the game logs come from the database, so run `python -m fbb.refresh`
  first for today's numbers. The simulation and the waiver wire read ESPN live.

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
  api/app.py          FastAPI: /api/teams, /api/lineup, /api/waivers, /api/schedule, /api/form (each takes ?team=),
                      /api/zscores (the z-score pool for team fit)
    src/zfit.ts       per-game z, fit, replacement level
  web/                Vite + React + TypeScript + Recharts
    src/App.tsx       state, data loading, layout
    src/components/   one file per panel
sql/analysis/dashboard_schedule.sql, dashboard_form.sql, dashboard_player_seasons.sql   the database queries
```
