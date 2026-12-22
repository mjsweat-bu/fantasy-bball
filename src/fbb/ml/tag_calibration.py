"""P(plays) given the model and ESPN's injury tag: refit the mapping fbb.ml.projections.combine_p_play serves.

    python -m fbb.ml.tag_calibration                 # every clean snapshot day of the season: fit, CV, log to MLflow
    python -m fbb.ml.tag_calibration --no-log        # print only
    python -m fbb.ml.tag_calibration --days 2026-11-16 2026-12-17

Why: fbb-projection's P(plays) never sees the tag, so it averages over every tag, while the lineup tools read the tag
live. A tag says the most about today's game: a starter the model had at 0.95 played 98% on the tag's day and 91%
three or more days later. So combine_p_play gives each player one P for a game today and one for later games.

Fit table (fit_table): for each clean snapshot day D (clean_days: D has a known first tip-off, from
raw.espn_pro_schedule, and every first capture of D's tags came before it; a day without games is left out), the
champion's rows as of D (fbb.ml.score.projection_rows, what a refresh on D's morning serves) for games D .. D + HORIZON
- 1, h = days after D; D's first_injury_status through ref.player_xwalk (no tag = ACTIVE); played = minutes > 0 in
core.player_games on that date. Dropped: players with no tag row on D, rows whose tag row has another NBA team (waived
or traded), and games no box score shows yet (the team hasn't played).

Fit (fit): ACTIVE / NORMAL rows, logistic regression on projections.active_terms (logit p, minutes / 10, their
product, same day); OUT rows of later days, on projections.out_terms (logit p). Today's OUT stays 0, and DAY_TO_DAY
and the other tags keep min(p, the tag's chance): fits of DAY_TO_DAY lost to that rule out of fold (study run
ea188f75edb14f77a8e4f89a1262718a). cross_validate: one game date held out at a time (a game is in the table once per
snapshot day that covers it), the old rule (the model's p for ACTIVE, 0 for OUT) vs the fit, log loss and Brier on the
ACTIVE and DAY_TO_DAY rows (all, 15+ projected minutes, same day with 15+, later days) and on the OUT rows of later
days, overall and per snapshot day. calibration: tag x same day or later
x minutes x p bin, played vs both arms (out of fold).

To ship a refit, copy its coefficients into projections.ACTIVE_COEF / OUT_LATER_COEF with the run id, and only when it
beats the old rule out of fold. Needs the database, MLflow (the champion) and the tag history (from 2026-11-12).
The shipped coefficients are from run 8586a4226211420e81a619119055bdb5 (2026-12-22; see projections.py).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from fbb.ml import projections as PR

HORIZON = 7               # days of games per snapshot day: the tools plan up to a week from today's tags
EXPERIMENT = "availability"
ROTATION = 15             # projected minutes for the "15+" slices (features.ROTATION_MIN)
MIN_OUT_ROWS = 30         # fewer OUT rows of later days than this: no OUT fit, later days stay 0
P_BINS = [0, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0001]
COLUMNS = ["snapshot_date", "game_date", "h", "nba_player_id", "player_name", "team", "tag", "p_play", "minutes",
           "played"]


# ---------------------------------------------------------------------------------------------- data

def clean_days(caps: pd.DataFrame, last_box=None) -> list:
    """Snapshot days whose tags all came before the day's first tip-off. caps: snapshot_date, first_tip,
    last_first_capture (one row per day). A day without a known tip-off is left out, and so is any day after
    last_box (the newest box score: no game of it has finished)."""
    tip = pd.to_datetime(caps["first_tip"], utc=True)
    ok = tip.notna() & (pd.to_datetime(caps["last_first_capture"], utc=True) < tip)
    days = pd.to_datetime(caps["snapshot_date"])
    if last_box is not None:
        ok &= days <= pd.Timestamp(last_box)
    return sorted(days[ok].dt.date)


def capture_days(season: int, read) -> pd.DataFrame:
    """Per snapshot day of the season: the latest first capture of a tag and the day's first tip-off (ET date)."""
    return read(f"""
        WITH tips AS (
            SELECT (to_timestamp((g ->> 'date')::bigint / 1000) AT TIME ZONE 'America/New_York')::date AS d,
                   min(to_timestamp((g ->> 'date')::bigint / 1000)) AS first_tip
            FROM raw.espn_pro_schedule s,
                 jsonb_array_elements(s.payload -> 'settings' -> 'proTeams') t,
                 jsonb_each(t -> 'proGamesByScoringPeriod') sp,
                 jsonb_array_elements(sp.value) g
            WHERE s.season = {int(season)}
            GROUP BY 1)
        SELECT i.snapshot_date, max(i.first_captured_at) AS last_first_capture, t.first_tip, count(*) AS n
        FROM raw.espn_injury_daily i LEFT JOIN tips t ON t.d = i.snapshot_date
        WHERE i.season = {int(season)}
        GROUP BY i.snapshot_date, t.first_tip ORDER BY 1""")


def load_tags(days, read) -> pd.DataFrame:
    """Each day's first tag per NBA player, with the tag row's NBA team (stats.nba.com codes)."""
    ds = ", ".join(f"'{pd.Timestamp(d).date()}'" for d in days)
    return read(f"""
        SELECT i.snapshot_date, x.nba_player_id, i.first_injury_status AS tag,
               core.nba_team_abbrev(i.pro_team) AS snap_team
        FROM raw.espn_injury_daily i JOIN ref.player_xwalk x ON x.espn_player_id = i.espn_player_id
        WHERE i.snapshot_date IN ({ds})""")


def load_box(first, last, read) -> pd.DataFrame:
    """Box-score rows (players who appeared) dated first .. last."""
    return read(f"""SELECT nba_player_id, game_date, team, minutes FROM core.player_games
                    WHERE game_date BETWEEN '{pd.Timestamp(first).date()}' AND '{pd.Timestamp(last).date()}'""")


def rebuild_rows(days, horizon: int = HORIZON, season: int | None = None):
    """(rows, version, run id): the champion's rows as of each day (fbb.ml.score.projection_rows, no v0 rows) for
    games day .. day + horizon - 1, as a refresh on that day's morning served them."""
    from fbb import config
    from fbb.ml import backtest as B
    from fbb.ml import features as F
    from fbb.ml import score as S

    season = season or config.current_season(min(days))
    model, version, run_id = S.load_champion()
    pg = F.load_player_games(first=season - 1, last=season)
    sched = S.schedule_frame(S.load_schedule(season))
    ps, pos = F.load_player_seasons(), F.load_positions()
    now = pd.Timestamp.now(tz="UTC")
    out = [S.finish(S.projection_rows(pg, ps, pos, season, d, horizon, sched, lambda g: B.predict(model, g), None),
                    version, run_id, now) for d in days]
    return pd.concat(out, ignore_index=True), version, run_id


def fit_table(rows: pd.DataFrame, tags: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """One row per snapshot day x player x game: rows (served rows: nba_player_id, player_name, team, game_date,
    asof_date, p_play, minutes) joined to that day's tag (tags: snapshot_date, nba_player_id, tag, snap_team) and the
    outcome (box: nba_player_id, game_date, team, minutes). Drops rows without a tag row, rows whose tag row is on
    another team, and games of a team with no box score that day."""
    r = rows.assign(game_date=pd.to_datetime(rows["game_date"]), asof_date=pd.to_datetime(rows["asof_date"]))
    tg = tags.assign(snapshot_date=pd.to_datetime(tags["snapshot_date"]))
    b = box.assign(game_date=pd.to_datetime(box["game_date"]))
    t = r.merge(tg, left_on=["asof_date", "nba_player_id"], right_on=["snapshot_date", "nba_player_id"], how="inner")
    t = t[t["snap_team"] == t["team"]]
    t = t.merge(b[["game_date", "team"]].drop_duplicates(), on=["game_date", "team"], how="inner")
    mins = b.groupby(["nba_player_id", "game_date"], as_index=False)["minutes"].sum()
    t = t.merge(mins.rename(columns={"minutes": "box_minutes"}), on=["nba_player_id", "game_date"], how="left")
    t = t.assign(played=(t["box_minutes"].fillna(0) > 0).astype(int), h=(t["game_date"] - t["asof_date"]).dt.days,
                 tag=t["tag"].fillna("ACTIVE"))
    return t[COLUMNS].sort_values(["snapshot_date", "game_date", "nba_player_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------- fit

def irls(X, y, ridge: float = 1e-6, iters: int = 100) -> np.ndarray:
    """Logistic regression coefficients by Newton steps (a tiny ridge keeps a flat direction finite)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-X @ b))
        w = mu * (1 - mu)
        step = np.linalg.solve(X.T @ (X * w[:, None]) + ridge * np.eye(X.shape[1]), X.T @ (y - mu) - ridge * b)
        b += step
        if np.abs(step).max() < 1e-10:
            break
    return b


def active_rows(t: pd.DataFrame) -> pd.Series:
    return t["tag"].isin(PR.FULL_PLAY) & t["minutes"].notna()


def out_later_rows(t: pd.DataFrame) -> pd.Series:
    return (t["tag"] == "OUT") & (t["h"] > 0)


def fit(t: pd.DataFrame) -> dict:
    """{'active': ACTIVE_TERMS -> coefficient, 'out_later': OUT_TERMS -> coefficient, or None with too few rows}."""
    a, o = t[active_rows(t)], t[out_later_rows(t)]
    ba = irls(PR.active_terms(a["p_play"], a["minutes"], a["h"] == 0), a["played"])
    out = {"active": dict(zip(PR.ACTIVE_TERMS, map(float, ba))), "out_later": None}
    if len(o) >= MIN_OUT_ROWS:
        out["out_later"] = dict(zip(PR.OUT_TERMS, map(float, irls(PR.out_terms(o["p_play"]), o["played"]))))
    return out


def rule_p(t: pd.DataFrame, status_probs: dict, default: float = 1.0) -> np.ndarray:
    """The rule before the calibration: the model's p for ACTIVE / NORMAL, min(p, the tag's chance) for other tags,
    0 for tags worth 0 (OUT, SUSPENSION, INJURY_RESERVE)."""
    s = t["tag"].map(lambda x: 1.0 if x in PR.FULL_PLAY else status_probs.get(x, default)).to_numpy(float)
    return np.where(s <= 0, 0.0, np.minimum(t["p_play"].to_numpy(float), s))


def mapped_p(t: pd.DataFrame, status_probs: dict, default: float = 1.0, active: dict = PR.ACTIVE_COEF,
             out_later: dict | None = PR.OUT_LATER_COEF) -> np.ndarray:
    """projections.combine_p_play on every row (same day = h == 0) with these coefficients (out_later None: 0)."""
    p, m, same = t["p_play"].to_numpy(float), t["minutes"].to_numpy(float), (t["h"] == 0).to_numpy()
    out = rule_p(t, status_probs, default)
    a = active_rows(t).to_numpy()
    out[a] = PR.p_active(p[a], m[a], same[a], active)
    if out_later is not None:
        o = out_later_rows(t).to_numpy()
        out[o] = PR.p_out_later(p[o], out_later)
    return out


def logloss(p, y) -> np.ndarray:
    p = np.clip(np.asarray(p, float), PR.P_CLIP, 1 - PR.P_CLIP)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def slices(t: pd.DataFrame, status_probs: dict, default: float = 1.0) -> dict:
    """Row masks (numpy) the arms are scored on. 'all': every row whose tag isn't worth 0 in status_probs (ACTIVE,
    DAY_TO_DAY, ...); OUT rows of later days are scored on their own."""
    zero = t["tag"].map(lambda x: x not in PR.FULL_PLAY and status_probs.get(x, default) <= 0).to_numpy(bool)
    m15, same = (t["minutes"] >= ROTATION).to_numpy(), (t["h"] == 0).to_numpy()
    return {"all": ~zero, f"min{ROTATION}": ~zero & m15, f"same_day_min{ROTATION}": ~zero & same & m15,
            "later_days": ~zero & ~same, "out_later_days": out_later_rows(t).to_numpy()}


def cross_validate(t: pd.DataFrame, status_probs: dict, default: float = 1.0) -> dict:
    """Out-of-fold scores, one game date held out at a time: a game is in the table once per snapshot day that
    covers it, so holding out snapshot days would let the fit see its outcome through another day.
    {'table' (arm x slice: n, log loss, Brier), 'by_day' (the same per snapshot day), 'rule', 'oof'}."""
    days = sorted(t["snapshot_date"].unique())
    rule, oof = rule_p(t, status_probs, default), np.full(len(t), np.nan)
    for g in sorted(t["game_date"].unique()):
        test = (t["game_date"] == g).to_numpy()
        c = fit(t[~test])
        oof[test] = mapped_p(t[test], status_probs, default, c["active"], c["out_later"])
    y, masks = t["played"].to_numpy(), slices(t, status_probs, default)
    table = []
    for arm, p in (("rule", rule), ("fit", oof)):
        for s, m in masks.items():
            if m.any():
                table.append({"arm": arm, "slice": s, "n": int(m.sum()), "logloss": logloss(p[m], y[m]).mean(),
                              "brier": ((p[m] - y[m]) ** 2).mean()})
    by_day = []
    for d in days:
        on = (t["snapshot_date"] == d).to_numpy()
        for s in ("all", "out_later_days"):
            m = on & masks[s]
            if m.any():
                by_day.append({"snapshot_date": pd.Timestamp(d).date(), "slice": s, "n": int(m.sum()),
                               "logloss_rule": logloss(rule[m], y[m]).mean(),
                               "logloss_fit": logloss(oof[m], y[m]).mean(),
                               "brier_rule": ((rule[m] - y[m]) ** 2).mean(),
                               "brier_fit": ((oof[m] - y[m]) ** 2).mean()})
    return {"table": pd.DataFrame(table), "by_day": pd.DataFrame(by_day), "rule": rule, "oof": oof}


def calibration(t: pd.DataFrame, rule, fitted) -> pd.DataFrame:
    """Reliability table: tag x same day / later x minutes (15+ or not) x the model's p bin; played vs both arms."""
    g = t.assign(rule=rule, fit=fitted, when=np.where(t["h"] == 0, "same day", "later"),
                 minutes_bin=np.where(t["minutes"] >= ROTATION, f"{ROTATION}+", f"<{ROTATION}"),
                 p_bin=pd.cut(t["p_play"], P_BINS, right=False).astype(str))
    return (g.groupby(["tag", "when", "minutes_bin", "p_bin"])
            .agg(n=("played", "size"), played=("played", "mean"), rule=("rule", "mean"), fit=("fit", "mean"))
            .reset_index())


# ---------------------------------------------------------------------------------------------- run

def summary(cv: dict) -> pd.DataFrame:
    """cv['table'] as one row per slice: n and each arm's log loss and Brier."""
    w = cv["table"].pivot(index="slice", columns="arm", values=["logloss", "brier"])
    w.columns = [f"{a}_{m}" for m, a in w.columns]
    return cv["table"].groupby("slice")["n"].first().to_frame().join(w)


def log_run(t, coef, cv, cal, days, skipped, version, run_id, horizon) -> str:
    """One MLflow run in `availability`: the data window, the coefficients, the CV and calibration tables, the table."""
    import mlflow

    from fbb.ml import features as F
    from fbb.ml import tracking

    tab = summary(cv)
    with tracking.start_run(EXPERIMENT, run_name="tag calibration: P(plays) x injury tag",
                            data_cutoff=str(t["game_date"].max().date()), feature_version=F.FEATURE_VERSION,
                            tags={"kind": "tag_calibration", "split": "live (out of sample for the champion)"}) as run:
        mlflow.log_params({
            "snapshot_days": ",".join(str(d) for d in days), "skipped_days": ",".join(skipped) or "-",
            "first_game": str(t["game_date"].min().date()), "last_game": str(t["game_date"].max().date()),
            "horizon_days": horizon, "projection_version": version, "projection_run_id": run_id,
            "tag_column": "raw.espn_injury_daily.first_injury_status", "outcome": "minutes > 0 in core.player_games",
            "cv": "leave-one-game-date-out", "p_clip": PR.P_CLIP, "minutes_cap": PR.MINUTES_CAP,
            "n_active": int(active_rows(t).sum()), "n_active_same_day": int((active_rows(t) & (t["h"] == 0)).sum()),
            "n_out_later": int(out_later_rows(t).sum()),
            **{f"active_{k}": round(v, 4) for k, v in coef["active"].items()},
            **({f"out_later_{k}": round(v, 4) for k, v in coef["out_later"].items()} if coef["out_later"] else {}),
        })
        for s, r in tab.iterrows():
            mlflow.log_metrics({f"{s}_{c}": float(v) for c, v in r.items() if c != "n" and pd.notna(v)})
        mlflow.log_text(json.dumps(coef, indent=2), "tag_calibration/coefficients.json")
        mlflow.log_text(cv["table"].to_csv(index=False), "tag_calibration/cv.csv")
        mlflow.log_text(cv["by_day"].to_csv(index=False), "tag_calibration/cv_by_day.csv")
        mlflow.log_text(cal.to_csv(index=False), "tag_calibration/calibration.csv")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fit_table.parquet"
            t.to_parquet(path, index=False)
            mlflow.log_artifact(str(path), "tag_calibration")
        return run.info.run_id


def main(argv=None) -> int:
    from fbb import config
    from fbb.db import read_sql
    from fbb.league import PLAY_PROB

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--days", nargs="*", default=None, help="snapshot days YYYY-MM-DD (default: every clean day)")
    ap.add_argument("--season", type=int, default=None, help="default: the current season")
    ap.add_argument("--horizon", type=int, default=HORIZON, help=f"days of games per snapshot day (default {HORIZON})")
    ap.add_argument("--no-log", action="store_true", help="print only, no MLflow run")
    a = ap.parse_args(argv)
    season = a.season or config.current_season()
    last_box = pd.to_datetime(read_sql(f"SELECT max(game_date) AS d FROM core.player_games WHERE season = {season}")
                              ["d"].iloc[0])
    caps = capture_days(season, read_sql)
    clean = clean_days(caps, last_box)
    days = sorted(dt.date.fromisoformat(d) for d in a.days) if a.days else clean
    for d in set(days) - set(clean):
        print(f"warning: {d} is not a clean snapshot day (tags after the first tip-off, no games, or none finished)")
    skipped = [str(pd.Timestamp(d).date()) for d in caps["snapshot_date"] if pd.Timestamp(d).date() not in days]
    if not days:
        print("no snapshot days to fit on")
        return 1
    rows, version, run_id = rebuild_rows(days, a.horizon, season)
    t = fit_table(rows, load_tags(days, read_sql), load_box(min(days), last_box, read_sql))
    coef = fit(t)
    cv = cross_validate(t, PLAY_PROB)
    cal = calibration(t, cv["rule"], cv["oof"])
    print(f"{len(t):,} rows from {len(days)} snapshot days ({days[0]} .. {days[-1]}), fbb-projection v{version}")
    print(summary(cv).round(4).to_string())
    print(cv["by_day"].round(4).to_string(index=False))
    print("coefficients:", json.dumps(coef, indent=1))
    if not a.no_log:
        print("MLflow run", log_run(t, coef, cv, cal, days, skipped, version, run_id, a.horizon), f"({EXPERIMENT})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
