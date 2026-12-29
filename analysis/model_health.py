"""Model health: is the served projection model (the fbb-projection @champion) still beating the v0 bar, week by week?

    python analysis/model_health.py             # print this season's scorecard, as the page shows it
    python analysis/model_health.py --tested 3  # rescore the test season for TESTED (needs the feature table and MLflow)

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

`scorecard` is what the page leads with, in plain numbers: percent less error than v0 (positive = the model is
better) with a 95% range, on regulars only.
- Regulars: MIN_MINUTES+ projected minutes, averaging the model's and v0's (so the filter favors neither). Deviance
  punishes a projection near zero without limit: on 2026-12-21 v0 gave a bench player 0 rebounds, he got 9, and that one
  row was 17% of v0's rebound error for the week. The all-player `metrics` above still have such rows.
- The nine categories are scored on the expected line (P(plays) x line, a missed game counts 0), FG% and FT% as the
  mean of their makes and attempts, and `overall` is their average: the recipe of the final test (fbb.ml.evaluate's
  `score`). `play` (Brier) and `minutes` (MAE, games played) are the pieces those lines are built from.
- Ranges: fbb.ml.evaluate's bootstrap, resampling whole dates and whole players together. Under MIN_DAYS days there is no
  range and no verdict: resampling one or two dates would hide the luck of the day.
- It covers the live version only, from the day it was first served.
- `tested` is the same scorecard on the season the model was tested on (TESTED), scored like the live rows: the same part
  of the season, long absences included. Left out when another version is live.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from fbb.ml import evaluate as E
from fbb.ml.score import ET, STATS, TABLE, compare_frame

METRICS = ["pplay_logloss", "pplay_brier", "mae_minutes", *(f"dev_{s}" for s in STATS)]
RETRAIN_METRICS = ("pplay_brier", "mae_minutes")
RETRAIN_WEEKS = 2
EMPTY_NOTE = "Live data starts with 2026-12-19 games; needs ~2–3 weeks to be meaningful."

MIN_MINUTES = 15               # scorecard: projected minutes that make a player a regular
MIN_DAYS = 3                   # scorecard: days of games before there's a range and a verdict
ITEMS = ["play", "minutes", *E.CATEGORIES]
# The scorecard on the season each version was tested on (percent less error than v0): `--tested` prints it. final_test is
# the published gain on the test's own rows (the whole season, players averaging 10+ minutes, no long absences; MLflow
# final-test run 10c321e3); scorecard() gives the same 5.38 on them.
TESTED = {"3": {"season": 2026, "since": "2025-12-19", "player_games": 13587, "final_test": 5.38,
                "overall": {"gain": 4.12, "lo": 3.09, "hi": 5.27},
                "items": {"play": 6.7, "minutes": 6.2, "pts": 4.4, "reb": 4.1, "ast": 4.8, "fg3m": 3.0, "stl": 3.1,
                          "blk": 3.4, "tov": 5.3, "fg_pct": 4.8, "ft_pct": 4.2}}}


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


def paired(proj: pd.DataFrame, actual: pd.DataFrame, version: str) -> pd.DataFrame:
    """One row per player-game that `version` and v0 both projected and his team played: played, the box score (0 when he
    sat) and both projections as model_* and v0_* (p_play, minutes, STATS)."""
    key, cols = ["nba_player_id", "game_date"], ["p_play", "minutes", *STATS]
    a = actual.assign(game_date=_dates(actual["game_date"]),
                      minutes=pd.to_numeric(actual["minutes"], errors="coerce").fillna(0.0))
    p = proj.assign(game_date=_dates(proj["game_date"]), model_version=proj["model_version"].astype(str))
    on = set(zip(a["team"], a["game_date"]))
    p = p[[k in on for k in zip(p["team"], p["game_date"])]]
    side = {tag: p.loc[p["model_version"] == v, key + cols].rename(columns={c: f"{tag}_{c}" for c in cols})
            for tag, v in (("model", str(version)), ("v0", "v0"))}
    box = a.groupby(key, as_index=False)[["minutes", *STATS]].sum()
    df = side["model"].merge(side["v0"], on=key).merge(box, on=key, how="left")
    df[["minutes", *STATS]] = df[["minutes", *STATS]].astype(float).fillna(0.0)
    return df.assign(played=(df["minutes"] > 0).astype(float)).reset_index(drop=True)


def regulars(df: pd.DataFrame) -> pd.DataFrame:
    """The rows of paired() projected for MIN_MINUTES+, averaging the model and v0."""
    return df[(df["model_minutes"] + df["v0_minutes"]) / 2 >= MIN_MINUTES].reset_index(drop=True)


def verdict(lo: float | None, hi: float | None) -> str:
    """better / worse when the whole range is on one side of zero, else close (no range included)."""
    if lo is None or hi is None:
        return "close"
    return "better" if lo > 0 else "worse" if hi < 0 else "close"


def scorecard(df: pd.DataFrame, boot: int = E.BOOT) -> dict | None:
    """{overall, items: {ITEMS: ...}, player_games, days} on paired() rows, each score {gain, lo, hi, verdict}: percent less
    error than v0, positive = the model is better, with its 95% range (None under MIN_DAYS days). `minutes` also has the
    average misses (model, v0). None when there's nothing to score."""
    played = (df["played"] == 1).to_numpy()
    if not played.any():
        return None
    every, one = np.ones(len(df), dtype=bool), np.ones(len(df))
    n_days = int(df["game_date"].nunique())

    def loss(tag, k):
        f = {c: df[f"{tag}_{c}"].to_numpy(float) for c in ("p_play", "minutes", *STATS)}
        if k == "play":
            return (np.clip(f["p_play"], 0, 1) - df["played"].to_numpy(float)) ** 2
        if k == "minutes":
            return np.abs(f["minutes"] - df["minutes"].to_numpy(float))
        return E.poisson_deviance(df[k], f["p_play"] * f[k])
    parts = {"play": ["play"], "minutes": ["minutes"], **E.CATEGORIES}
    keys = [k for ks in parts.values() for k in ks]
    items = [(loss(tag, k), played if k == "minutes" else every, one, every) for k in keys for tag in ("model", "v0")]
    means, _, reps = E._boot(items, E.resamples(df, boot))
    at = {k: 2 * i for i, k in enumerate(keys)}
    with np.errstate(invalid="ignore", divide="ignore"):
        point = {i: np.mean([1 - means[at[k]] / means[at[k] + 1] for k in ks]) for i, ks in parts.items()}
        rep = {i: np.mean([1 - reps[:, at[k]] / reps[:, at[k] + 1] for k in ks], axis=0) for i, ks in parts.items()}
    point["overall"] = np.mean([point[c] for c in E.CATEGORIES])
    rep["overall"] = np.mean([rep[c] for c in E.CATEGORIES], axis=0)

    def score(i):
        lo, hi = (float(100 * x) for x in np.nanpercentile(rep[i], [2.5, 97.5])) if n_days >= MIN_DAYS else (None, None)
        return {"gain": float(100 * point[i]), "lo": lo, "hi": hi, "verdict": verdict(lo, hi)}
    out = {i: score(i) for i in ITEMS}
    m = at["minutes"]
    out["minutes"] |= {"model": float(means[m]), "v0": float(means[m + 1])}
    return {"overall": score("overall"), "items": out, "player_games": len(df), "days": n_days}


def season_scorecard(proj: pd.DataFrame, actual: pd.DataFrame, wins: list[dict], boot: int = E.BOOT) -> dict | None:
    """The page's scorecard: scorecard() on regulars over the live version's finished days, one per fantasy week (`weeks`:
    the days this version was live, `complete` when that's the whole week) and the tested season's (`tested`, None for a
    version not in TESTED). None when v0 wasn't served or nobody qualifies."""
    if not wins:
        return None
    version = wins[-1]["version"]
    df = regulars(paired(proj, actual, version))
    df = df[df["game_date"] <= pd.Timestamp(wins[-1]["end"])].reset_index(drop=True)
    card = scorecard(df, boot) if len(df) else None
    if card is None:
        return None
    weeks = []
    for w in (w for w in wins if w["version"] == version):
        part = df[df["game_date"].between(pd.Timestamp(w["start"]), pd.Timestamp(w["end"]))].reset_index(drop=True)
        c = scorecard(part, boot) if len(part) else None
        if c is not None:
            start, end = part["game_date"].min().date(), part["game_date"].max().date()
            whole = w["complete"] and start <= w["start"] and end >= w["end"]        # not when it went live mid-week
            weeks.append({"week": w["week"], "start": start, "end": end, "complete": whole}
                         | c["overall"] | {"player_games": c["player_games"]})
    return card | {"version": version, "min_minutes": MIN_MINUTES, "start": df["game_date"].min().date(),
                   "end": df["game_date"].max().date(), "weeks": weeks, "tested": TESTED.get(version)}


def tested_scorecard(version: int, since: str = "12-19") -> dict:
    """A TESTED entry: registered fbb-projection `version` and the v0 bar on the test season of the current feature table,
    scored like the live rows: regulars, from `since` (the month and day it went live) to the fantasy season's end, long
    absences (`extended` rows) included. A second look at a season the final test already used: for reference, never to
    choose a model."""
    from fbb.ml import features as F
    from fbb.ml import models as M
    from fbb.ml import pyfunc, tracking

    tracking.configure()
    model = pyfunc.load_composite(version)
    df = pd.read_parquet(F.OUT_DIR / M.CURRENT)
    df = df[df["split"].isin(["train", "valid", "test"])].reset_index(drop=True)
    v0 = M.v0_bar_scored(df, "test")
    rows = df.loc[v0.index]
    pred = model.predict(rows)
    cols = ["p_play", "minutes", *STATS]
    out = pd.concat([rows[["nba_player_id", "game_date", "season"]], rows[["played", "minutes", *STATS]].astype(float).fillna(0.0),
                     pred[cols].add_prefix("model_"), v0[[f"pred_{c}" for c in cols]].set_axis([f"v0_{c}" for c in cols], axis=1)],
                    axis=1)
    season = int(rows["season"].iloc[0])
    start = pd.Timestamp(f"{season - 1 if int(since[:2]) >= 8 else season}-{since}")
    c = scorecard(regulars(out[E.in_window(rows) & (_dates(rows["game_date"]) >= start) & ~E.biased_first_rows(rows)]))
    return {"season": season, "since": str(start.date()), "player_games": c["player_games"],
            "overall": {k: round(c["overall"][k], 2) for k in ("gain", "lo", "hi")},
            "items": {i: round(x["gain"], 1) for i, x in c["items"].items()}}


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
        "scorecard": season_scorecard(proj, actual, wins),
        "retrain": retrain_flag(wins) | {"rule": f"diff > 0 on {' or '.join(RETRAIN_METRICS)} in each of the last "
                                                 f"{RETRAIN_WEEKS} complete weeks"},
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


def main(argv=None):
    """Print this season's scorecard, or with --tested the test season's (a TESTED entry)."""
    import argparse
    import json

    from fbb import config

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--tested", type=int, metavar="VERSION", help="rescore this fbb-projection version's test season")
    a = ap.parse_args(argv)
    print(json.dumps(tested_scorecard(a.tested) if a.tested else payload(config.current_season())["scorecard"], indent=1,
                     default=str))


if __name__ == "__main__":
    main()
