"""Pre-compute the dashboard for the static site (GitHub Pages): every team's start/sit for the next
game days, waivers, schedule, game logs and the team-fit pool, as plain JSON files.

    .venv/bin/python dashboard/export_static.py --out /tmp/fbb-plain [--days 8] [--sims 4000] [--workers 4]

The files are the same JSON the API returns, named after the request:
    teams.json, zscores.json, player_map.json, trade_values.json, league.json, model_health.json, breakouts.json (league-wide), schedule_<team>.json, form_<team>.json, roster_<team>.json,
    lineup_<team>_<YYYY-MM-DD>.json, waivers_<team>_<week>.json, meta.json
A day with nothing to decide (no games left, all tipped off) is written as {"__error": "..."}. Data that crashed also
gets "__failed": true, a warning in the log and, once the rest of the site is published, a red workflow run.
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
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from espn_api.requests.espn_requests import ESPNUnknownError

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "api"))

ET = ZoneInfo("America/New_York")


class CachedRequests:
    """Wraps espn_api's EspnFantasyRequests: identical requests are answered from memory, and one that fails on the way
    (dropped connection, ESPN 5xx) is asked again, which espn_api doesn't do. The waits are fbb.espn_live's."""
    WAITS = (2, 4, 8)       # seconds

    def __init__(self, req):
        self._req, self._memo = req, {}

    def _call(self, name, kwargs):
        key = name + json.dumps(kwargs, sort_keys=True, default=str)
        if key not in self._memo:
            self._memo[key] = self._ask(getattr(self._req, name), kwargs)
        return self._memo[key]

    def _ask(self, call, kwargs):
        for wait in self.WAITS:
            try:
                return call(**kwargs)
            except (requests.RequestException, ESPNUnknownError):
                time.sleep(wait)
        return call(**kwargs)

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


def failed(what, e):
    """{"__error": ...} for the page in place of data that crashed ("__failed" tells it from a day with nothing to decide),
    and a warning on the workflow run. The run's log is public: it gets the kind of error and our line that raised it,
    never the message, which can name a host."""
    frames = traceback.extract_tb(e.__traceback__)
    ours = [f for f in frames if Path(f.filename).is_relative_to(HERE.parent) and "site-packages" not in f.filename]
    at = (ours or frames)[-1]
    print(f"::warning::couldn't {what}: {type(e).__name__} at {Path(at.filename).name}:{at.lineno}", flush=True)
    return {"__error": f"couldn't {what} ({type(e).__name__}: {e})", "__failed": True}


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
            out[t] = failed("compute this day", e)
    return date, out


def run_waivers(team, week):
    app = _worker_setup()
    try:
        w = app.get_waivers(week=week, avail=None, keep=None, team=team)
        w.pop("markdown", None)                      # the page doesn't use it
        return team, week, w
    except Exception as e:
        return team, week, failed("search free agents", e)


def trade_values_or_error(app, team):
    """The Trade page's values, or {"__error": ...} (shown on the page) if they can't be built, e.g. the ages
    cache is behind and would need stats.nba.com. The rest of the export goes on either way."""
    try:
        return app.get_trade_values(team=team)
    except app.HTTPException as e:
        return {"__error": str(e.detail)}
    except Exception as e:
        return failed("compute the trade values", e)


def league_or_error(app, team):
    """The League page's payload, or {"__error": ...} (shown on the page) so the rest of the export goes on."""
    try:
        return app.get_league(team=team)
    except Exception as e:
        return failed("build the league page", e)


def model_health_or_error(app, team):
    """The Model health tab's payload, or {"__error": ...} (shown on the page) so the rest of the export goes on."""
    try:
        return app.get_model_health(team=team)
    except Exception as e:
        return failed("build the model health page", e)


def breakouts_or_error(app, team):
    """The Breakout watch payload, or {"__error": ...} (shown in the panel) so the rest of the export goes on."""
    try:
        return app.get_breakouts(team=team)
    except Exception as e:
        return failed("load the breakout alerts", e)


def roster_or_error(app, team):
    """One team's Roster tab, or {"__error": ...} (shown on the page) so the rest of the export goes on."""
    try:
        return app.get_roster(team=team)
    except app.HTTPException as e:
        return {"__error": str(e.detail)}
    except Exception as e:
        return failed("build the roster report", e)


def plan_days(schedule, n):
    """([(date, fantasy week)] of the next n game days, [weeks]). A day without a week can't be simulated: ESPN gives a
    playoff round's days a week only once the round is set."""
    days = sorted({(r["game_date"], int(r["matchup_period"])) for r in schedule if r["matchup_period"] is not None})[:n]
    return days, sorted({mp for _, mp in days})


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

    crashed = []

    def write(name, data):
        if isinstance(data, dict) and data.get("__failed"):
            crashed.append(name)
        (a.out / name).write_text(json.dumps(app.clean(data), separators=(",", ":"), ensure_ascii=False), encoding="utf-8")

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
    days, weeks = plan_days(schedule, a.days)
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
                broke = sum("__failed" in p for p in per_team.values())
                quiet = sum("__error" in p for p in per_team.values()) - broke
                print(f"  {date}: {len(per_team) - quiet - broke} lineups" + (f", {quiet} nothing to decide" if quiet else "")
                      + (f", {broke} FAILED" if broke else ""), flush=True)
            else:
                t, w, payload = r
                write(f"waivers_{t}_{w}.json", payload)

    write("meta.json", {"generated_at": datetime.now(ET), "sims": a.sims, "days": [d for d, _ in days],
                        "weeks": weeks, "teams": teams, "refresh": os.environ.get("REFRESH_RESULT") or None})
    print(f"done: {len(list(a.out.glob('*.json')))} files in {time.time() - t0:.0f}s"
          + (f"; FAILED, shown as an error on the page: {', '.join(sorted(crashed))}" if crashed else ""), flush=True)
    if os.environ.get("GITHUB_OUTPUT"):                  # the workflow turns red after publishing, so GitHub emails the owner
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"failed={len(crashed)}\n")


if __name__ == "__main__":
    main()
