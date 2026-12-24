"""Pre-compute the dashboard for the static site (GitHub Pages): every team's start/sit for the next
game days, waivers, schedule, game logs and the team-fit pool, as plain JSON files.

    .venv/bin/python dashboard/export_static.py --out /tmp/fbb-plain [--days 8] [--sims 4000] [--workers 4]

The files are the same JSON the API returns, named after the request:
    teams.json, zscores.json, player_map.json, trade_values.json, league.json, model_health.json, breakouts.json (league-wide), schedule_<team>.json, form_<team>.json, roster_<team>.json,
    lineup_<team>_<YYYY-MM-DD>.json, waivers_<team>_<week>.json, meta.json
A day with nothing to decide (no games left, all tipped off) is written as {"__error": "..."}.
meta.json's "refresh" is the site workflow's refresh-job result (env REFRESH_RESULT: success, failure,
cancelled or skipped; null when run by hand), so the page can say when the data behind it didn't update.

Then dashboard/web/scripts/encrypt-data.mjs encrypts them with DASHBOARD_PASSWORD into the site.
Never publish --out itself: it's the unencrypted league data.

Reads ESPN live and the database (read-only). ESPN's league-wide answers are the same for every team,
so each worker caches them: 12 teams cost about as many ESPN requests as one.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "api"))

ET = ZoneInfo("America/New_York")


class CachedRequests:
    """Wraps espn_api's EspnFantasyRequests: identical requests are answered from memory."""

    def __init__(self, req):
        self._req, self._memo = req, {}

    def _call(self, name, kwargs):
        key = name + json.dumps(kwargs, sort_keys=True, default=str)
        if key not in self._memo:
            self._memo[key] = getattr(self._req, name)(**kwargs)
        return self._memo[key]

    def league_get(self, **kwargs):
        return self._call("league_get", kwargs)

    def get(self, **kwargs):
        return self._call("get", kwargs)

    def __getattr__(self, name):
        return getattr(self._req, name)


_patched = False


def _worker_setup():
    """Load the app once per worker and make lineup.analyze() share one cached ESPN client."""
    global _patched
    import app
    if not _patched:
        import lineup
        real_client, cache = lineup.client, {}
        lineup.client = lambda season: cache.setdefault(season, CachedRequests(real_client(season)))
        _patched = True
    return app


def run_day(date, teams, sims):
    """Start/sit for every team on one day: {team: payload or {"__error": ...}}."""
    app = _worker_setup()
    out = {}
    for t in teams:
        try:
            out[t] = app.lineup_result(t, date, {}, sims)
        except app.lineup.LineupError as e:
            out[t] = {"__error": str(e)}
        except Exception as e:                       # one team failing shouldn't sink the run
            out[t] = {"__error": f"couldn't compute this day ({type(e).__name__}: {e})"}
    return date, out


def run_waivers(team, week):
    app = _worker_setup()
    try:
        w = app.get_waivers(week=week, avail=None, keep=None, team=team)
        w.pop("markdown", None)                      # the page doesn't use it
        return team, week, w
    except Exception as e:
        return team, week, {"__error": f"couldn't search free agents ({type(e).__name__}: {e})"}


def trade_values_or_error(app, team):
    """The Trade page's values, or {"__error": ...} (shown on the page) if they can't be built, e.g. the ages
    cache is behind and would need stats.nba.com. The rest of the export goes on either way."""
    try:
        return app.get_trade_values(team=team)
    except app.HTTPException as e:
        return {"__error": str(e.detail)}
    except Exception as e:
        return {"__error": f"couldn't compute the trade values ({type(e).__name__}: {e})"}


def league_or_error(app, team):
    """The League page's payload, or {"__error": ...} (shown on the page) so the rest of the export goes on."""
    try:
        return app.get_league(team=team)
    except Exception as e:
        return {"__error": f"couldn't build the league page ({type(e).__name__}: {e})"}


def model_health_or_error(app, team):
    """The Model health tab's payload, or {"__error": ...} (shown on the page) so the rest of the export goes on."""
    try:
        return app.get_model_health(team=team)
    except Exception as e:
        return {"__error": f"couldn't build the model health page ({type(e).__name__}: {e})"}


def breakouts_or_error(app, team):
    """The Breakout watch payload, or {"__error": ...} (shown in the panel) so the rest of the export goes on."""
    try:
        return app.get_breakouts(team=team)
    except Exception as e:
        return {"__error": f"couldn't load the breakout alerts ({type(e).__name__}: {e})"}


def roster_or_error(app, team):
    """One team's Roster tab, or {"__error": ...} (shown on the page) so the rest of the export goes on."""
    try:
        return app.get_roster(team=team)
    except app.HTTPException as e:
        return {"__error": str(e.detail)}
    except Exception as e:
        return {"__error": f"couldn't build the roster report ({type(e).__name__}: {e})"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="folder for the plain JSON (not published)")
    ap.add_argument("--days", type=int, default=8, help="game days to simulate, from today (default 8)")
    ap.add_argument("--sims", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--teams", type=int, nargs="*", help="only these team ids (default: all)")
    a = ap.parse_args(argv)
    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    app = _worker_setup()

    def write(name, data):
        (a.out / name).write_text(json.dumps(app.clean(data), separators=(",", ":"), ensure_ascii=False))

    teams_resp = app.get_teams()
    teams = a.teams or [t["team_id"] for t in teams_resp["teams"]]
    write("teams.json", teams_resp)
    write("zscores.json", app.get_zscores())
    write("player_map.json", app.get_player_map(team=teams_resp["default"]))   # the same for every team
    write("trade_values.json", trade_values_or_error(app, teams_resp["default"]))   # likewise; no simulation
    write("league.json", league_or_error(app, teams_resp["default"]))               # likewise
    write("model_health.json", model_health_or_error(app, teams_resp["default"]))   # likewise
    write("breakouts.json", breakouts_or_error(app, teams_resp["default"]))         # likewise
    schedule = None
    for t in teams:
        rows = app.get_schedule(days=14, team=t)
        schedule = schedule or rows
        write(f"schedule_{t}.json", rows)
        write(f"form_{t}.json", app.get_form(team=t))
        write(f"roster_{t}.json", roster_or_error(app, t))
    print(f"database files done ({time.time() - t0:.0f}s)", flush=True)

    # game days from today (US Eastern), and the matchup weeks they fall in
    days = sorted({(r["game_date"], r["matchup_period"]) for r in schedule})[: a.days]
    weeks = sorted({mp for _, mp in days})
    print(f"simulating {len(days)} days x {len(teams)} teams at {a.sims} sims on {a.workers} workers", flush=True)

    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs = [pool.submit(run_day, d, teams, a.sims) for d, _ in days]
        jobs += [pool.submit(run_waivers, t, w) for t in teams for w in weeks]
        for f in as_completed(jobs):
            r = f.result()
            if len(r) == 2:
                date, per_team = r
                for t, payload in per_team.items():
                    write(f"lineup_{t}_{date}.json", payload)
                bad = sum("__error" in p for p in per_team.values())
                print(f"  {date}: {len(per_team) - bad} lineups" + (f", {bad} nothing to decide" if bad else ""), flush=True)
            else:
                t, w, payload = r
                write(f"waivers_{t}_{w}.json", payload)

    write("meta.json", {"generated_at": datetime.now(ET), "sims": a.sims, "days": [d for d, _ in days],
                        "weeks": weeks, "teams": teams, "refresh": os.environ.get("REFRESH_RESULT") or None})
    print(f"done: {len(list(a.out.glob('*.json')))} files in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
