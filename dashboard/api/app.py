"""Start/sit dashboard API: the lineup simulator and the waiver planner over HTTP, plus
roster schedules and game logs from the database.

    .venv/bin/python -m uvicorn app:app --app-dir dashboard/api --port 8000     (from the repo root)

Endpoints (JSON; all GET but the two POSTs at the end). Every GET but /api/teams takes &team=<team_id>
(default TEAM_ID); POST /api/trade-sim takes the team in its body:
    /api/teams                                             the league's teams this season
    /api/lineup?date=YYYY-MM-DD&sims=4000&avail=Name=0.5   analysis/lineup.py analyze() for one day
    /api/waivers?week=9&avail=...&keep=Name                analysis/daily_lineup.py build(): pickups
        both take &proj=model|blend (default model): player lines from the served ML projections
        (ml.player_projections via src/fbb/ml/projections.py), falling back to the ESPN blend when the
        table is missing, empty or stale; the payload's proj_source says which was used and why
    /api/schedule                                          sql/analysis/dashboard_schedule.sql
    /api/form                                              sql/analysis/dashboard_form.sql
    /api/zscores                                           the z-score pool for team fit (league-wide)
    /api/player-map                                        sql/analysis/dashboard_player_map.sql: every player
                                                           this season, owner, positions, windowed per-game lines
                                                           (league-wide; ?team= is checked but doesn't change it)
    /api/trade-values                                      analysis/trade_values.py build(): every rostered player's
                                                           (and played free agent's) value now, talent and 5-year
                                                           projection by category, ESPN rater (league-wide, like player-map),
                                                           plus `similar`: analysis/similar_players.py, players with the
                                                           same category shape in the served projections
    /api/roster                                            analysis/roster_report.py report(): each player's value by window
                                                           (last 10, season, last season, career, projected), a tag (Keep,
                                                           Hold, Watch, Swap, Stream, Injured), what replacing him does to the
                                                           next matchups, lookalikes, and the moves to make (per team)
    /api/league                                            analysis/league_state.py build(): the League page, standings,
                                                           luck, all-time records by manager, head-to-head, records book,
                                                           activity, bench losses (sql/analysis/league_*.sql; league-wide)
    /api/model-health                                      analysis/model_health.py payload(): the served projection model
                                                           (fbb-projection @champion) vs the v0 bar per fantasy week on
                                                           finished days, fbb.ml.score.compare_frame on ml.player_projections
                                                           and core.player_games (sql/analysis/model_health_*.sql), plus
                                                           the retrain flag (league-wide; empty windows + note until the
                                                           first served day is scored; never queries MLflow), and
                                                           `similar`: analysis/similar_health.py, do lookalikes stay alike
    /api/breakouts                                         src/fbb/ml/breakout.py payload(): the newest ml.breakout_alerts
                                                           list (free agents whose role may grow) and how the finished
                                                           lists did, plus `fit`: the listed players' projected z
                                                           by category (league-wide; empty list + note without the table)
    POST /api/trade-sim                                    analysis/trade_values.py simulate_trade(): rest-of-season
                                                           league simulation, as is vs a trade (live app only)
    POST /api/refresh-cache                                forget cached results

Reads only: ESPN live (lineups, injury tags, scores) and the database (read_query). Nothing is
written to ESPN or the database. Binds to localhost and answers only Host: localhost / 127.0.0.1
(ALLOWED_HOSTS). It uses the credentials in .env / .api.env, so don't expose it to a network
(the shared site is the static build: dashboard/export_static.py).
If dashboard/web/dist exists (npm run build), it's served at /.
"""
import math
import sys
import threading
import time
from datetime import date, datetime
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "analysis")]   # fbb package + analysis scripts

import lineup  # noqa: E402  (analysis/lineup.py)
from fbb import config  # noqa: E402
from fbb.league import CATS, TEAM_ID  # noqa: E402  (CATS: display order)
from fbb.db import read_query  # noqa: E402
from trade_eval import SIM_CATS, compare  # noqa: E402

SEASON = config.current_season()
CACHE_SECONDS = 300               # ESPN data changes during the day; 5 minutes is fresh enough
SIM_TO_CAT = dict(zip(SIM_CATS, ["PTS", "REB", "AST", "STL", "BLK", "3PM", "TO", "FG%", "FT%"]))

ALLOWED_HOSTS = ["localhost", "127.0.0.1"]   # localhost only; also blocks DNS rebinding from a web page

app = FastAPI(title="fantasy-bball start/sit")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)

_cache, _cache_lock, _sim_lock = {}, threading.Lock(), threading.Lock()


def cached(key, fn):
    """fn() once per key per CACHE_SECONDS. One simulation runs at a time (they're CPU-bound)."""
    with _cache_lock:
        hit = _cache.get(key)
        if hit and time.time() - hit[0] < CACHE_SECONDS:
            return hit[1]
    with _sim_lock:
        with _cache_lock:                       # another request may have filled it meanwhile
            hit = _cache.get(key)
            if hit and time.time() - hit[0] < CACHE_SECONDS:
                return hit[1]
        value = fn()
        with _cache_lock:
            _cache[key] = (time.time(), value)
        return value


def clean(x):
    """JSON-safe: numpy scalars/arrays to Python, NaN/inf to None, dates to ISO strings."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return None if math.isnan(x) or math.isinf(x) else x
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, (datetime, date)):
        return x.isoformat()
    return x


def parse_avail(avail):
    """["Name=0.5", ...] -> {"Name": 0.5}"""
    out = {}
    for item in avail or []:
        name, _, p = item.rpartition("=")
        try:
            out[name.strip()] = min(max(float(p), 0.0), 1.0)
        except ValueError:
            raise HTTPException(400, f"avail must look like 'Name=0.5', got {item!r}")
    return out


_teams = {"at": 0.0, "rows": None}


def league_teams():
    """This season's teams (id, name, abbrev, record). Cached for an hour on its own, outside the
    simulation lock, so the team picker never waits behind a running simulation. team_name and abbrev are the
    owner's label and initials (fbb.owners), never the ESPN team name: the dashboard shows owners only."""
    if _teams["rows"] is None or time.time() - _teams["at"] > 3600:
        from fbb.owners import anonymize_teams
        df = anonymize_teams(read_query("league_teams.sql"))     # all seasons, so labels match the League page
        df = df[df.season == int(SEASON)].drop_duplicates("team_id").sort_values("team_id")
        df = df[["team_id", "team_name", "abbrev", "wins", "losses", "ties", "playoff_seed"]]
        _teams.update(at=time.time(), rows=clean(df.astype(object).where(df.notna(), None).to_dict("records")))
    return _teams["rows"]


def team_labels() -> dict:
    """{team_id: owner label} for this season (what the dashboard shows instead of team names)."""
    return {t["team_id"]: t["team_name"] for t in league_teams()}


def check_team(team, teams=None):
    """team if it's in the league this season, else a 404."""
    ids = {t["team_id"] for t in (teams if teams is not None else league_teams())}
    if team not in ids:
        raise HTTPException(404, f"no team {team} in the {SEASON} league (teams: {sorted(ids)})")
    return team


def cats9(v):
    """A LINE-ordered total as {category: value} (FG% and FT% as ratios)."""
    return {SIM_TO_CAT[c]: x for c, x in zip(SIM_CATS, lineup.fmt9(v))}


# ---------------------------------------------------------------- start/sit
PROJ_KINDS = ("model", "blend")


def load_projections(kind="model", load=None):
    """(Projections or None, proj_source) for ?proj=. 'model' reads ml.player_projections through
    fbb.ml.projections.load() and falls back to the blend when it's missing, empty, stale or unreadable.
    proj_source: {requested, used, version, fallback (reason or None), note (the tools' proj_note)}."""
    if kind not in PROJ_KINDS:
        raise HTTPException(400, f"proj must be one of {PROJ_KINDS}, got {kind!r}")
    src = {"requested": kind, "used": "blend", "version": None, "fallback": None, "note": "blend (?proj=blend)"}
    if kind == "blend":
        return None, src
    if load is None:
        from fbb.ml.projections import load
    try:
        proj, note = load()
    except Exception as e:                       # load() guards its first read only
        proj, note = None, f"model projections unreadable ({type(e).__name__})"
    if proj is None:
        return None, {**src, "fallback": note, "note": f"blend (fallback: {note})"}
    return proj, {**src, "used": "model", "version": str(proj.version), "note": f"model {note}"}


_proj_cache, _proj_lock = {}, threading.Lock()


def projections(kind="model"):
    """load_projections(kind), shared by requests for CACHE_SECONDS. Its own lock, not memo's: a slow DB read
    (Neon waking up) must not stall the other memo users (the trade Model, League)."""
    with _proj_lock:
        hit = _proj_cache.get(kind)
        if hit and time.time() - hit[0] < CACHE_SECONDS:
            return hit[1]
        value = load_projections(kind)
        _proj_cache[kind] = (time.time(), value)
        return value


def lineup_result(team, date, overrides, sims, kind="model"):
    """The /api/lineup payload (also used by the static export)."""
    proj, src = projections(kind)
    R = lineup.analyze(team, date, overrides, sims=sims, proj=proj, proj_note=src["note"])
    return {**lineup_payload(R), "proj_source": src, "blend_players": R.get("blend_players", [])}


def per_cat9(v):
    """Per-category P(win) from sim order to dashboard category names."""
    return {SIM_TO_CAT[c]: x for c, x in zip(SIM_CATS, v)}


def lineup_payload(R):
    C, best = R["cands"], R["best"]
    target = R["target"]
    slot_of = {j: s for j, s in zip(best["set"], best["slots"])}
    marginal = {m["player"]: m for m in R["marginal"]}
    I = lineup.I

    players = []
    for j, p in enumerate(C):
        tip, opp, home = R["games"][p["pro"]][target]
        l = p["line"]
        m = marginal[p["name"]]
        now = lineup.SLOT_OF_ID.get(p["slot"], "IR" if p["slot"] == lineup.IR_SLOT else "BE")
        players.append({
            "name": p["name"], "pos": [s for s in lineup.SLOTS[:5] if s in p["elig"]],
            "status": p["status"], "p_play": p["p_play"], "now": now,
            "start": slot_of.get(j), "lock": j in R["locks"], "tossup": j in R["tossups"],
            "game": {"tip": tip, "opp": opp, "home": home},
            "line": {"PTS": l[I["PTS"]], "REB": l[I["REB"]], "AST": l[I["AST"]], "3PM": l[I["FG3M"]],
                     "STL": l[I["STL"]], "BLK": l[I["BLK"]], "TO": l[I["TOV"]],
                     "FG%": l[I["FGM"]] / max(l[I["FGA"]], 1e-9), "FGA": l[I["FGA"]],
                     "FT%": l[I["FTM"]] / max(l[I["FTA"]], 1e-9), "FTA": l[I["FTA"]]},
            "z9": p["z"]["z9"],
            "p_win_with": m["with"]["p_win"], "p_win_without": m["without"]["p_win"],
            "if_out": m["if_out"],
            # per-category odds of the best lineup with / without him (same draws): why he starts or sits
            "cats_with": per_cat9(m["with"]["per_cat"]), "cats_without": per_cat9(m["without"]["per_cat"]),
            "would_bench": [] if j in best["set"] else [C[k]["name"] for k in best["set"] if k not in m["with"]["set"]],
        })

    # lineups compared, as paired differences vs the recommended one (same random draws)
    bw = R["sims_for"](best["set"])["win"]
    compared = []
    for label, e in R["compared"].items():
        d = R["sims_for"](e["set"])["win"] - bw
        compared.append({"label": label, "starters": len(e["set"]), "p_win": e["p_win"], "exp_cats": e["cats"],
                         "diff": float(d.mean()), "se": float(d.std() / math.sqrt(R["sims"])),
                         "names": [C[j]["name"] for j in e["set"]],
                         "per_cat": per_cat9(e["per_cat"])})

    names, mine = team_labels(), R["mine"]                # owner labels, not R["names"] (ESPN team names)
    has_game_today = lambda p: target in R["games"].get(p["pro"], {})
    out = [p["name"] for p in mine if R["has_game"](p["pro"], target) and p["p_play"] == 0]
    no_game = [p["name"] for p in mine if not has_game_today(p)]
    # players sitting in an active slot on ESPN who can't help that day: bench them. Not the ones whose game has
    # tipped (R["locked"]): ESPN keeps those where they are, and a starter among them holds his slot
    locked_names = {p["name"] for p in R["locked"]}
    wasted = [p["name"] for p in mine if p["slot"] not in (lineup.BENCH_SLOT, lineup.IR_SLOT)
              and p["name"] not in locked_names and (not R["has_game"](p["pro"], target) or p["p_play"] == 0)]
    locked_starters = sorted(({"slot": lineup.SLOT_OF_ID[p["slot"]], "name": p["name"]} for p in R["locked"]
                              if p["slot"] in lineup.SLOT_OF_ID), key=lambda x: lineup.SLOTS.index(x["slot"]))
    score = None
    if R["live"]:
        r0 = compare(R["base_me"], R["base_opp"])
        score = {"me": cats9(R["base_me"]), "opp": cats9(R["base_opp"]),
                 "w": int((r0 > 0).sum()), "l": int((r0 < 0).sum()), "t": int((r0 == 0).sum())}
    current = next((c for c in compared if c["label"] == "as currently set on ESPN"), None)

    return clean({
        "generated_at": R["now"], "sims": R["sims"],
        "date": R["target_date"], "scoring_period": target,
        "matchup": {"period": R["mp"], "me": names.get(R["team"], f"Team {R['team']}"),
                    "opp": names.get(R["opp_id"], f"Team {R['opp_id']}"),
                    "first_day": R["sp_dates"][R["lo"]], "last_day": R["sp_dates"][R["hi"]],
                    "live": R["live"], "score": score},
        "recommended": {"p_win": best["p_win"], "exp_cats": best["cats"],
                        "lineup": sorted(({"slot": s, "name": C[j]["name"]} for j, s in zip(best["set"], best["slots"])),
                                         key=lambda x: lineup.SLOTS.index(x["slot"]))},
        "current_p_win": current["p_win"] if current else None,
        "moves": {"start": [p["name"] for p in players if p["start"] and p["now"] in ("BE", "IR")],
                  "bench": [p["name"] for p in players if not p["start"] and p["now"] not in ("BE", "IR")] + wasted},
        "players": players,
        "not_counted": out, "locked": [p["name"] for p in R["locked"]], "locked_starters": locked_starters,
        "no_slot": [p["name"] for p in R.get("no_slot", [])],      # a game to come, but every slot he fits is locked
        "no_game": no_game,
        "compared": compared,
        "categories": [{"cat": SIM_TO_CAT[c], "me": cats9(best["my_mean"])[SIM_TO_CAT[c]],
                        "opp": cats9(R["tot_opp"].mean(0))[SIM_TO_CAT[c]], "p_win": p}
                       for c, p in zip(SIM_CATS, best["per_cat"])],
        "unknown_avail": R["unknown"],
    })


@app.get("/api/teams")
def get_teams():
    return {"default": TEAM_ID, "season": SEASON, "teams": league_teams()}


@app.get("/api/lineup")
def get_lineup(date: str | None = None, sims: Annotated[int, Query(ge=500, le=20000)] = 4000,
               avail: Annotated[list[str] | None, Query()] = None, team: int = TEAM_ID, proj: str = "model"):
    check_team(team)
    overrides = parse_avail(avail)
    if proj not in PROJ_KINDS:
        raise HTTPException(400, f"proj must be one of {PROJ_KINDS}, got {proj!r}")
    key = ("lineup", team, date, sims, tuple(sorted(overrides.items())), proj)

    def run():
        try:
            return lineup_result(team, date, overrides, sims, proj)
        except lineup.LineupError as e:
            raise HTTPException(409, str(e))
    return cached(key, run)


# ---------------------------------------------------------------- waiver wire
@app.get("/api/waivers")
def get_waivers(week: int | None = None, avail: Annotated[list[str] | None, Query()] = None,
                keep: Annotated[list[str] | None, Query()] = None, team: int = TEAM_ID, proj: str = "model"):
    import daily_lineup                                   # analysis/daily_lineup.py
    from fbb.espn_live import LiveLeague
    check_team(team)
    overrides = parse_avail(avail)
    if proj not in PROJ_KINDS:
        raise HTTPException(400, f"proj must be one of {PROJ_KINDS}, got {proj!r}")
    key = ("waivers", team, week, tuple(sorted(overrides.items())), tuple(sorted(keep or [])), proj)

    def run():
        model, src = projections(proj)
        dyn, dyn_note = try_dynasty_values()
        md, summary = daily_lineup.build(LiveLeague(season=SEASON), team, week_no=week,
                                         avail=overrides, keep=keep or [], proj=model, proj_note=src["note"],
                                         names=team_labels(), dynasty=dyn, dynasty_note=dyn_note)
        if md is None:
            return {"reason": summary, "pickups": [], "proj_source": src}
        return clean({**summary, "markdown": md, "proj_source": src})
    return cached(key, run)


# ---------------------------------------------------------------- database
@app.get("/api/schedule")
def get_schedule(days: Annotated[int, Query(ge=1, le=30)] = 14, team: int = TEAM_ID):
    check_team(team)
    df = cached(("schedule", team, days), lambda: read_query("dashboard_schedule.sql", season=SEASON,
                                                             team_id=team, days_ahead=days))
    return clean(df.astype(object).where(df.notna(), None).to_dict("records"))


@app.get("/api/form")
def get_form(team: int = TEAM_ID):
    check_team(team)
    df = cached(("form", team), lambda: read_query("dashboard_form.sql", season=SEASON, team_id=team))
    return clean(df.astype(object).where(df.notna(), None).to_dict("records"))


@app.get("/api/zscores")
def get_zscores():
    """The 9-cat z-score model of analysis/trade_eval.py for this season: per-game z = (stat − pool mean)
    / pool sd vs the top-156 pool (TO negative; FG%/FT% as makes above the pool rate on the player's
    attempts). Returns the pool parameters, so the page can score any game or window of games
    (z-scores are linear, so a window's z is the mean of its games' z), and every player's season z by
    category, so it can find replacement level (players ranked 157-180) for any set of categories."""
    from trade_eval import POOL, zscore_season
    UI = {"PTS": "PTS", "REB": "REB", "AST": "AST", "FG3M": "3PM", "STL": "STL", "BLK": "BLK",
          "TOV": "TO", "FG": "FG%", "FT": "FT%"}

    def build():
        d = read_query("dashboard_player_seasons.sql", season=SEASON)
        rows, p = zscore_season(d, 5, list(UI))
        params = {UI[c]: {"mean": p[c][0], "sd": p[c][1]} for c in UI}
        z = rows[["PLAYER_NAME", "PLAYER_ID", "espn_player_id", "GP"] + ["z_" + c for c in UI]]
        pool = [{"name": n, "nba_player_id": int(i), "espn_player_id": None if e != e else int(e),   # e != e: NaN (no ESPN match)
                 "gp": int(g), "z": {UI[c]: round(float(v), 4) for c, v in zip(UI, vals)}}
                for n, i, e, g, *vals in z.itertuples(index=False)]
        return clean({"season": SEASON, "pool_size": POOL, "fg_rate": p["fg"], "ft_rate": p["ft"],
                      "params": params, "players": pool})
    return cached(("zscores",), build)


MAP_WINDOWS = [("career", "Since 2021-22"), ("season", "This season"), ("last15", "Last 15"),
               ("last5", "Last 5"), ("last3", "Last 3")]
MAP_STATS = ["gp", "min", "pts", "reb", "ast", "fg3m", "stl", "blk", "tov", "fg_pct", "ft_pct"]


def player_map_payload(df, season=SEASON):
    """dashboard_player_map.sql's rows (player x window) -> one entry per player with his windows nested.
    positions "PG,SG" -> ["PG", "SG"]; a missing fantasy_team_id (or 0) is a free agent (None)."""
    def num(v, digits):
        return None if v is None or v != v else round(float(v), digits)     # v != v: NaN

    players, as_of = {}, None
    for r in df.to_dict("records"):
        pid = int(r["nba_player_id"])
        if pid not in players:
            owner, espn = r.get("fantasy_team_id"), r.get("espn_player_id")
            players[pid] = {
                "nba_player_id": pid,
                "espn_player_id": None if espn is None or espn != espn else int(espn),
                "player_name": r["player_name"], "nba_team": r["nba_team"],
                "positions": [p for p in (r.get("positions") or "").split(",") if p],
                "fantasy_team_id": None if owner is None or owner != owner or int(owner) == 0 else int(owner),
                "stats": {},
            }
        players[pid]["stats"][r["win"]] = {
            k: (int(r[k]) if k == "gp" else num(r[k], 4 if k.endswith("_pct") else 2)) for k in MAP_STATS}
        if r.get("roster_as_of") is not None and r["roster_as_of"] == r["roster_as_of"]:
            as_of = r["roster_as_of"]
    return clean({"season": season, "roster_as_of": as_of,
                  "windows": [{"key": k, "label": label} for k, label in MAP_WINDOWS],
                  "players": list(players.values())})


@app.get("/api/player-map")
def get_player_map(team: int = TEAM_ID):
    """Every player who has played this regular season: ids (NBA and ESPN, for headshots later), name,
    NBA team, ESPN position eligibility, current fantasy owner and per-game lines for the windows in
    MAP_WINDOWS. League-wide: the page marks the selected team's players itself, so ?team= is only
    checked (like every endpoint) and the static site needs one file."""
    check_team(team)
    return cached(("player-map",), lambda: player_map_payload(read_query("dashboard_player_map.sql", season=SEASON)))


# ---------------------------------------------------------------- trade analyzer
_memo, _memo_lock = {}, threading.RLock()     # re-entrant: a League memo builds the Model memo
UI_TO_TE = {"PTS": "PTS", "REB": "REB", "AST": "AST", "3PM": "FG3M", "STL": "STL", "BLK": "BLK",
            "TO": "TOV", "FG%": "FG", "FT%": "FT"}


def memo(key, fn):
    """Like cached(), but outside the simulation lock, for building blocks that cached() jobs share
    (the trade Model, a team's League): cached() isn't re-entrant."""
    with _memo_lock:
        hit = _memo.get(key)
        if hit and time.time() - hit[0] < CACHE_SECONDS:
            return hit[1]
        value = fn()
        _memo[key] = (time.time(), value)
        return value


def trade_model():
    import trade_values
    return memo(("trade-model",), lambda: trade_values.build_model(SEASON))


def dynasty_values():
    """dynasty.Values: who is a franchise player and what a drop costs later (analysis/dynasty.py). Raises if they can't be had, for
    the pages that must not suggest a drop without them (Roster, Trade)."""
    import dynasty
    m = trade_model()                                    # outside memo(), which isn't re-entrant
    return memo(("dynasty",), lambda: dynasty.load(SEASON, m))


def try_dynasty_values():
    """(Values, None), or (empty Values, why), for pages that work without them: Start/sit's pickups still know the widely
    rostered players from ESPN's live numbers, and Breakouts only leaves its long-term columns out."""
    import dynasty
    return dynasty.try_load(SEASON, load=lambda season, m: dynasty_values())


@app.get("/api/trade-values")
def get_trade_values(team: int = TEAM_ID):
    """analysis/trade_values.py: for every rostered player and every free agent who has played this season,
    this season's z by category, talent z (trade_eval Model.talent), the 5-season projection by category with
    games share (Model.projection), age, ESPN's player rater, owner, positions and injury tag; plus the
    season's z pool, so the page can do any trade's math (and replacement level for any categories).
    `similar`: each player's lookalikes by category shape (analysis/similar_players.py), empty with a note when
    the served projections are missing or stale. League-wide: ?team= is only checked, so the static site needs one file."""
    import similar_players
    import trade_values
    check_team(team)

    def run():
        proj, src = projections("model")
        return clean({**trade_values.build(SEASON, trade_model(), dynasty_values()),
                      "similar": similar_players.build(proj, src["fallback"])})
    try:
        return cached(("trade-values",), run)
    except trade_values.StaleCache as e:            # never fall through to stats.nba.com
        raise HTTPException(409, str(e))


class TradeSim(BaseModel):
    team: int = TEAM_ID
    partner: int
    give: list[int] = Field(min_length=1, max_length=6)       # ESPN player ids
    get: list[int] = Field(min_length=1, max_length=6)
    drop: list[int] = Field(default_factory=list, max_length=6)
    cats: list[str] = Field(default_factory=lambda: list(UI_TO_TE), min_length=1)
    sims: int = Field(300, ge=50, le=500)
    modes: list[str] = Field(default_factory=lambda: ["talent"], min_length=1)


def trade_names(rosters, ids, team, what):
    """ESPN ids -> player names, all on `team`'s roster, else a 400."""
    on = rosters[rosters.team_id == team].set_index("player_id").player_name
    bad = [i for i in ids if i not in on.index]
    if bad:
        raise HTTPException(400, f"{what}: players {bad} aren't on team {team}'s roster")
    return [on[i] for i in ids]


def check_trade_ids(players, req, limit):
    """400 unless give/drop are on req.team, get is on req.partner, no one is both given and dropped, and
    there are no more drops than the roster limit requires (trade_values.roster_moves). players: the
    /api/trade-values players. Cheap, so it runs before a League is built under the simulation lock."""
    import trade_values
    owner = {p["espn_player_id"]: p["fantasy_team_id"] for p in players}
    for what, ids, team in (("give", req.give, req.team), ("get", req.get, req.partner), ("drop", req.drop, req.team)):
        bad = [i for i in ids if owner.get(i) != team]
        if bad:
            raise HTTPException(400, f"{what}: players {bad} aren't on team {team}'s roster")
    if set(req.drop) & set(req.give) or len(set(req.give)) < len(req.give) or len(set(req.get)) < len(req.get):
        raise HTTPException(400, "a player appears twice (given twice, or given and dropped)")
    size = sum(1 for p in players if p["fantasy_team_id"] == req.team)
    need, _ = trade_values.roster_moves(size, len(req.give), len(req.get), limit or 18)
    if len(req.drop) > need:
        raise HTTPException(400, f"this trade needs {need} drop(s), got {len(req.drop)}")


@app.post("/api/trade-sim")
def post_trade_sim(req: TradeSim):
    """Rest-of-season simulation of the whole league, as rosters stand vs after the trade, for the team and
    the partner: P(playoffs), P(title), expected final wins and expected category wins (trade_eval.League).
    'talent' = projected talent, 'form' = this season only. About 30 s per mode at 300 seasons the first
    time for a team and categories; the as-is league is reused for 5 minutes, so the next trade is faster.
    Reads only; runs only when asked (the page's Simulate button)."""
    import trade_eval
    import trade_values
    teams = league_teams()
    check_team(req.team, teams)
    check_team(req.partner, teams)
    if req.partner == req.team:
        raise HTTPException(400, "partner must be another team")
    bad = [c for c in req.cats if c not in UI_TO_TE] + [m for m in req.modes if m not in ("talent", "form")]
    if bad:
        raise HTTPException(400, f"unknown categories or modes: {bad}")
    targets = [UI_TO_TE[c] for c in CATS if c in req.cats]
    modes = [m for m in ("talent", "form") if m in req.modes]
    tvp = get_trade_values(req.team)
    check_trade_ids(tvp["players"], req, tvp.get("roster_limit"))
    limit = tvp.get("roster_limit") or 18
    key = ("trade-sim", req.team, req.partner, tuple(sorted(req.give)), tuple(sorted(req.get)),
           tuple(sorted(req.drop)), tuple(targets), req.sims, tuple(modes))

    def run():
        st = memo(("trade-league", req.team, tuple(targets)), lambda: {
            "L": trade_eval.League(trade_values.with_targets(trade_model(), targets), SEASON, req.team, {}),
            "bases": {}})
        L = st["L"]
        give = trade_names(L.rosters, req.give, req.team, "give")
        get = trade_names(L.rosters, req.get, req.partner, "get")
        drop = trade_names(L.rosters, req.drop, req.team, "drop")
        t0 = time.time()
        out = trade_values.simulate_trade(L, give, get, req.partner, drop, req.sims, modes, st["bases"], limit,
                                          later=dynasty_values().by_name(zip(L.rosters.player_id, L.rosters.player_name)))
        return clean({"team": req.team, "partner": req.partner, "sims": req.sims, "targets": req.cats,
                      "seconds": time.time() - t0, "weeks": [L.week_ids[0], L.n_reg], "note": L.note,
                      "give": give, "get": get, "drop": drop, "modes": out})
    return cached(key, run)


# ---------------------------------------------------------------- league
@app.get("/api/league")
def get_league(team: int = TEAM_ID):
    """The League page ("state of the league"): this week's matchups with category scores, standings with
    all-play luck and category strength, all-time records by manager (managers, not teams, carry across seasons),
    head-to-head, the records book, moves and trades, and weeks lost to the bench. analysis/league_state.py on
    sql/analysis/league_*.sql. League-wide: the page highlights the selected team itself, so ?team= is only
    checked and the static site needs one file (league.json)."""
    import league_state                                   # analysis/league_state.py
    check_team(team)
    return cached(("league",), lambda: clean(league_state.build(SEASON)))


# ---------------------------------------------------------------- roster report
@app.get("/api/roster")
def get_roster(team: int = TEAM_ID):
    """The Roster tab: analysis/roster_report.py for one team, as of the last database refresh (never ESPN). Without
    served projections there is nothing to judge a move on: no players and the reason in `note`."""
    import roster_report
    import trade_values
    from zoneinfo import ZoneInfo
    check_team(team)
    proj, src = projections("model")
    head = {"season": SEASON, "model": src["version"], "note": src["fallback"], "settings": roster_report.settings(),
            "tested": roster_report.TESTED}
    if proj is None:
        return {**head, "team": team, "as_of": None, "matchups": [], "odds": None, "players": [], "moves": [], "stream": None,
                "people": {}}

    def run():
        now = datetime.now(ZoneInfo("America/New_York"))
        today = now.date()
        m = trade_model()                               # the league-wide part is shared by the 12 teams
        dyn = dynasty_values()
        S, weeks, spots, as_of = memo(("roster-shared", today), lambda: roster_report.load(SEASON, today, proj, m, dyn))
        return clean({**head, "as_of": as_of, **roster_report.report(S, m, weeks, team, spots, now)})
    try:
        return cached(("roster", team), run)
    except trade_values.StaleCache as e:                # never fall through to stats.nba.com
        raise HTTPException(409, str(e))


# ---------------------------------------------------------------- model health
@app.get("/api/model-health")
def get_model_health(team: int = TEAM_ID):
    """The Model health tab: is the live projection model still beating the v0 bar? Weekly windows (ESPN fantasy
    weeks) of fbb.ml.score.compare_frame on served projections vs box scores, diff = model - v0 (negative = model
    winning), and the retrain flag. `similar`: do the Similar players lookalikes stay alike (analysis/similar_health.py)?
    The breakout alerts' record comes with /api/breakouts. League-wide: ?team= is only checked, so the static site needs one file."""
    import model_health                                   # analysis/model_health.py
    import similar_health
    check_team(team)
    return cached(("model-health",), lambda: clean({**model_health.payload(SEASON),
                                                    "similar": similar_health.payload(SEASON)}))


@app.get("/api/breakouts")
def get_breakouts(team: int = TEAM_ID):
    """The Breakouts tab and its track record (Model health): fbb.ml.breakout on ml.breakout_alerts, plus `fit`, each
    listed player's projected z by category (analysis/similar_players.py), so the page can value him for any build
    (null without projections), and `long_term`: the listed players' long-term value and the best free agents by it
    (analysis/dynasty.py; null without values). League-wide: ?team= is only checked, so the static site needs one file."""
    import dynasty
    import similar_players
    from fbb.ml import breakout
    check_team(team)

    def run():
        out = breakout.payload(SEASON)
        ids = [int(p["espn_player_id"]) for p in out["players"]]
        try:                                      # a projection problem must not hide the list
            fit = similar_players.fit_vectors(projections("model")[0], ids) if ids else None
        except Exception as e:                    # noqa: BLE001
            print(f"breakouts: no fit ({type(e).__name__})")          # not the message: the site build's log is public
            fit = None
        values, why = try_dynasty_values()
        return clean({**out, "fit": fit, "long_term": None if why else dynasty.outlook(values, ids)})
    return cached(("breakouts",), run)


@app.post("/api/refresh-cache")
def refresh_cache():
    """Forget cached results so the next request reads ESPN and the database again."""
    with _cache_lock:
        _cache.clear()
    with _memo_lock:
        _memo.clear()
    with _proj_lock:
        _proj_cache.clear()
    _teams["rows"] = None
    return {"ok": True}


# ---------------------------------------------------------------- built frontend (optional)
DIST = ROOT / "dashboard" / "web" / "dist"


def spa_file(dist: Path, path: str) -> Path:
    """The file under dist for a request path, else index.html (client-side routes). The path is
    resolved first, so ../ (also sent as ..%2F) or a symlink can't reach a file outside dist, e.g. .env."""
    root = dist.resolve()
    f = (root / path).resolve()
    return f if path and f.is_relative_to(root) and f.is_file() else root / "index.html"


def mount_spa(app: FastAPI, dist: Path) -> None:
    """Serve the built front end at / (assets plus a catch-all for the app's routes)."""
    app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        return FileResponse(spa_file(dist, path))


if DIST.exists():
    mount_spa(app, DIST)
