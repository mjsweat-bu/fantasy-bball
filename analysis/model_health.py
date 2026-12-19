"""Model health: is the served projection model (the fbb-projection @champion) still beating the v0 bar, week by week?

The dashboard's Model health tab (/api/model-health). Reads what fbb.ml.score served (ml.player_projections: the
champion and v0 for the same rows) against core.player_games, and runs fbb.ml.score.compare_frame (the same table
`python -m fbb.ml.score --compare` logs to MLflow, but nothing is logged here) once per window:

- Windows are the league's fantasy weeks (ESPN matchup periods, core.team_schedule), never weekdays. A day outside
  every known week (only if the schedule query came back empty) falls in a 7-day bucket from the first such day.
  A window is `complete` when it covers its whole week, first game day to last (so the first live week, served
  from 2026-12-19 only, is partial).
- Only finished days: dated before today (US Eastern) and with box scores in core.player_games, so a refresh that
  hasn't run yet just leaves the newest day out.
- Every metric is lower-is-better (P(plays) log loss and Brier, minutes MAE, mean Poisson deviance per stat);
  diff = model - v0, so a negative diff means the model is winning.
- Retrain flag: diff > 0 on pplay_brier or mae_minutes in each of the last RETRAIN_WEEKS complete weeks.

The champion's test-season reference (the projections experiment's final-test `test.*` metrics) lives only in MLflow,
and the dashboard doesn't query MLflow, so the payload's `reference` is None.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd

from fbb.ml.score import ET, STATS, TABLE, compare_frame

METRICS = ["pplay_logloss", "pplay_brier", "mae_minutes", *(f"dev_{s}" for s in STATS)]
RETRAIN_METRICS = ("pplay_brier", "mae_minutes")
RETRAIN_WEEKS = 2
EMPTY_NOTE = "Live data starts with 2026-12-19 games; needs ~2–3 weeks to be meaningful."


def _dates(s) -> pd.Series:
    return pd.to_datetime(s).dt.normalize()


def windows(dates, weeks: pd.DataFrame) -> list[dict]:
    """Finished game days grouped by fantasy week. weeks: matchup_period, first_day, last_day. One dict per window,
    oldest first: week (None for a fallback bucket), start / end (first and last day scored), first_day / last_day
    (the week's scheduled game days), complete (every game day of the week scored) and dates."""
    days = sorted(set(pd.to_datetime(pd.Series(list(dates)), errors="coerce").dropna().dt.normalize()))
    wk = weeks.assign(first_day=_dates(weeks["first_day"]), last_day=_dates(weeks["last_day"])) if len(weeks) else None
    groups: dict = {}
    loose = []
    for d in days:
        hit = wk[(wk["first_day"] <= d) & (wk["last_day"] >= d)] if wk is not None else []
        if len(hit):
            r = hit.iloc[0]
            groups.setdefault(("w", int(r["matchup_period"])), (r["first_day"], r["last_day"], []))[2].append(d)
        else:
            loose.append(d)
    while loose:                                   # 7-day buckets of days no known week covers
        lo = loose[0]
        hi = lo + pd.Timedelta(days=6)
        groups[("b", lo)] = (lo, hi, [d for d in loose if d <= hi])
        loose = [d for d in loose if d > hi]
    out = []
    for (kind, k), (first, last, ds) in groups.items():
        out.append({"week": k if kind == "w" else None, "start": ds[0].date(), "end": ds[-1].date(),
                    "first_day": first.date(), "last_day": last.date(),
                    "complete": bool(ds[0] <= first and ds[-1] >= last), "dates": ds})
    return sorted(out, key=lambda w: w["start"])


def score_window(proj: pd.DataFrame, actual: pd.DataFrame, dates) -> dict | None:
    """compare_frame on one window's days: {version, rows, played, metrics: {model, v0, diff}} (v0 / diff None when
    v0 wasn't served), or None when nothing can be scored. If the champion changed mid-window, the window keeps the
    newest champion's days (compare_frame wants one model next to v0)."""
    days = set(dates)
    p = proj[_dates(proj["game_date"]).isin(days)].assign(game_date=lambda f: _dates(f["game_date"]))
    a = actual[_dates(actual["game_date"]).isin(days)].assign(
        game_date=lambda f: _dates(f["game_date"]),
        minutes=lambda f: pd.to_numeric(f["minutes"], errors="coerce").fillna(0.0))
    played_team = set(zip(a["team"], a["game_date"]))
    p = p[[k in played_team for k in zip(p["team"], p["game_date"])]]
    models = p[p["model_version"].astype(str) != "v0"]
    if models.empty:
        return None
    version = str(models.sort_values("game_date")["model_version"].iloc[-1])
    served = set(models.loc[models["model_version"].astype(str) == version, "game_date"])
    p = p[p["model_version"].astype(str).isin([version, "v0"]) & p["game_date"].isin(served)]
    table = compare_frame(p.assign(model_version=p["model_version"].astype(str)), a)
    rec = {r["model_version"]: r for r in table.to_dict("records")}
    m = rec[version]

    def pick(r):
        return {k: r[k] for k in METRICS} if r is not None else None
    return {"version": version, "rows": int(m["rows"]), "played": int(m["played"]),
            "metrics": {"model": pick(m), "v0": pick(rec.get("v0")), "diff": pick(rec.get("diff"))}}


def retrain_flag(wins: list[dict], metrics=RETRAIN_METRICS, n: int = RETRAIN_WEEKS) -> dict:
    """{flag, metrics, weeks}: the metrics whose diff was > 0 in each of the last n complete windows (a window without
    a diff counts as not losing). Partial weeks don't count: a day or two is too noisy to act on."""
    done = [w for w in wins if w["complete"]][-n:]
    if len(done) < n:
        return {"flag": False, "metrics": [], "weeks": [w["week"] for w in done]}
    bad = [k for k in metrics
           if all(w["metrics"]["diff"] is not None and (w["metrics"]["diff"].get(k) or 0) > 0 for w in done)]
    return {"flag": bool(bad), "metrics": bad, "weeks": [w["week"] for w in done]}


def build(proj: pd.DataFrame, actual: pd.DataFrame, weeks: pd.DataFrame, today, source: str | None = None) -> dict:
    """The /api/model-health payload from served projections, box scores and the season's weeks (all before
    `today`). Empty windows + `note` when no finished day can be scored yet."""
    today = pd.Timestamp(today).normalize()
    proj = proj[_dates(proj["game_date"]) < today] if len(proj) else proj
    actual = actual[_dates(actual["game_date"]) < today] if len(actual) else actual
    wins = []
    if len(proj) and len(actual):
        days = set(_dates(proj["game_date"])) & set(_dates(actual["game_date"]))
        for w in windows(days, weeks):
            s = score_window(proj, actual, w.pop("dates"))
            if s is not None:
                wins.append(w | s)
    return {
        "as_of": today.date(),
        "first_date": wins[0]["start"] if wins else None,
        "last_date": wins[-1]["end"] if wins else None,
        "version": wins[-1]["version"] if wins else None,
        "metrics": METRICS,
        "windows": wins,
        "retrain": retrain_flag(wins) | {"rule": f"diff > 0 on {' or '.join(RETRAIN_METRICS)} in each of the last "
                                                 f"{RETRAIN_WEEKS} complete weeks"},
        "reference": None,
        "reference_note": "test-season metrics are in MLflow (projections experiment, final-test run); not read here",
        "source": source,
        "note": None if wins else EMPTY_NOTE,
    }


def load(season: int, today, read=None):
    """(proj, actual, weeks, source) from the database; proj is empty and source says why when the table can't be
    read. `read` (file, **params -> DataFrame) is for tests."""
    if read is None:
        from fbb.db import read_query as read
    day = str(pd.Timestamp(today).date())
    empty = pd.DataFrame(columns=["nba_player_id", "game_date", "model_version", "team"])
    try:
        proj = read("model_health_projections.sql", season=season, today=day)
    except Exception as e:                            # no table yet, no database, no network
        return empty, empty, pd.DataFrame(), f"{TABLE} unavailable ({type(e).__name__})"
    if proj.empty:
        return proj, empty, pd.DataFrame(), f"{TABLE} has no rows before {day}"
    since = str(_dates(proj["game_date"]).min().date())
    actual = read("model_health_actuals.sql", since=since, today=day)
    weeks = read("model_health_weeks.sql", season=season)
    return proj, actual, weeks, TABLE


def payload(season: int, today=None, read=None) -> dict:
    """load() + build() as of today (US Eastern by default)."""
    today = today or dt.datetime.now(ET).date()
    proj, actual, weeks, source = load(season, today, read)
    return build(proj, actual, weeks, today, source)
