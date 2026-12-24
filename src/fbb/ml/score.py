"""Serve the champion projection model: write ml.player_projections for today's and the coming days' games.

    python -m fbb.ml.score                    # as of today (US Eastern): 21 days of games, write the table
    python -m fbb.ml.score --dry-run          # same rows, saved to data/ml/projections/ instead (no database write)
    python -m fbb.ml.score --days 7 --asof 2026-12-18
    python -m fbb.ml.score --compare          # served projections vs actuals on finished dates, model vs v0 (MLflow)
    python -m fbb.ml.score --weekly           # each finished fantasy week, logged once (fbb.refresh runs this)

`fbb.refresh` runs it after the build (owner role; `--skip-score` skips it). Rows are built as of the morning of
the as-of day with the backtest's builder (fbb.ml.backtest.asof_build + game_rows): features.build on last season's
and this season's box scores dated before that day, plus a placeholder game; then one row per player x scheduled
game (core.team_schedule, the published schedule) with that game's schedule columns and the opponent's as-of
profile. Box scores of the as-of day itself are never read, so a run after some games tipped gives the same rows.

Players: everyone with a box score this season (last season's players before opening night), on his last
box-score team. Models: fbb-projection@champion (refused unless its run's feature_version tag equals
features.FEATURE_VERSION; predictions go through the pyfunc serving guard) and, for the same rows, the v0 bar
(model_version 'v0', fit on the feature table's training seasons as in fbb.ml.baseline), so the live comparison is
a query. A write replaces every row dated from the as-of day on (all versions) in one transaction.
"""
from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from fbb import config
from fbb.ml import backtest as B
from fbb.ml import features as F

ET = ZoneInfo("America/New_York")
TABLE = "ml.player_projections"
DDL = config.SQL_BUILD_DIR / "11_ml_projections.sql"
HORIZON = 21           # days of games per run (the static dashboard export covers about 3 weeks)
ALIAS = "champion"
STATS = ["pts", "reb", "ast", "stl", "blk", "tov", "fg3m", "fgm", "fga", "ftm", "fta"]
QCOLS = ["minutes_p10", "minutes_p50", "minutes_p90"]
COLUMNS = ["nba_player_id", "game_date", "model_version", "espn_player_id", "player_name", "season", "game_id",
           "team", "opponent", "asof_date", "scored_at", "model_run_id", "p_play", "minutes", *QCOLS, *STATS]
SAVE_DIR = F.OUT_DIR / "projections"
LIVE_EXPERIMENT = "backtests"


# ---------------------------------------------------------------------------------------------- schedule

def load_schedule(season: int) -> pd.DataFrame:
    """core.team_schedule rows of the season (one per team per game), NBA team codes. Postponed games are left
    out: schedule_frame would count one as a game, making the team's next game a fake back-to-back."""
    from fbb.db import read_sql
    return read_sql(f"""
        SELECT season, espn_game_id::text AS game_id, game_date, core.nba_team_abbrev(team) AS team,
               core.nba_team_abbrev(opponent) AS opponent, is_home
        FROM core.team_schedule WHERE season = {int(season)} AND NOT postponed""")


def schedule_frame(ts: pd.DataFrame, conferences: dict | None = None) -> pd.DataFrame:
    """The published schedule as fbb.ml.backtest.season_schedule returns it (game_id, team, game_date, opponent and
    SCHEDULE_COLS from features.team_games), from schedule rows instead of box scores. Reads dates, teams and
    home/away only."""
    s = ts[["season", "game_id", "game_date", "team", "opponent", "is_home"]].copy()
    s["game_date"] = pd.to_datetime(s["game_date"])
    s["game_id"] = s["game_id"].astype(str)
    s = s.assign(result=None, **{c: 0.0 for c in ["minutes", "pts", "reb", "oreb", "ast", "stl", "blk", "tov",
                                                    "fg3m", "fga", "fta"]})
    tg = F.team_games(s, conferences)
    out = tg[["season", "game_id", "team", "game_date", "opponent"] + B.SCHEDULE_COLS].copy()
    out["is_home"] = out["is_home"].astype(float)
    return out


# ---------------------------------------------------------------------------------------------- rows

def players(pg: pd.DataFrame, season: int, asof) -> pd.DataFrame:
    """Who to score as of `asof`: everyone with a box score this season before it (last season's players before
    opening night), on his last box-score team."""
    pg = pg[pd.to_datetime(pg["game_date"]) < pd.Timestamp(asof)]
    this = pg.loc[pg["season"] == season, "nba_player_id"]
    ids = this if len(this) else pg.loc[pg["season"] == season - 1, "nba_player_id"]
    return B.teams_asof(pg, season, asof, set(ids.astype(int)))


def projection_rows(pg, player_seasons, positions, season: int, asof, days: int, schedule: pd.DataFrame,
                    predict_model, predict_v0, conferences: dict | None = None) -> pd.DataFrame:
    """One row per player x scheduled game dated asof .. asof + days - 1 and per version: predict_model(game rows)
    and predict_v0(build, anchor rows) (frames with p_play, minutes, STATS; the model's also QCOLS). v0 predicts
    each player's as-of row and carries it to his games, as in the backtest; predict_v0 None = model rows only."""
    asof = pd.Timestamp(asof).normalize()
    end = asof + pd.Timedelta(days=days - 1)
    who = players(pg, season, asof)
    build, anchors = B.asof_build(pg, player_seasons, positions, season, asof, who, conferences)
    games = B.game_rows(anchors, schedule, asof, end)
    real = anchors[anchors["nba_player_id"] > 0]
    m = predict_model(games)
    preds = [("model", m)]
    if predict_v0 is not None:
        a0 = predict_v0(build, real)
        preds.append(("v0", a0.set_axis(real["nba_player_id"].astype("int64").to_numpy()).loc[
            games["nba_player_id"].astype("int64").to_numpy()].set_axis(games.index)))
    keys = games[["nba_player_id", "espn_player_id", "player_name", "season", "game_id", "game_date", "team",
                  "opponent"]].assign(asof_date=asof)
    out = [keys.join(pred[["p_play", "minutes", *STATS] + [c for c in QCOLS if c in pred]]) for _, pred in preds]
    rows = pd.concat(out, keys=[a for a, _ in preds], names=["arm", None]).reset_index(level=0)
    for c in QCOLS:
        if c not in rows:
            rows[c] = np.nan
    return rows.reset_index(drop=True)


def finish(rows: pd.DataFrame, version: str, run_id: str, scored_at) -> pd.DataFrame:
    """Table rows: model_version / model_run_id per arm, scored_at, column order, plain types."""
    out = rows.assign(model_version=np.where(rows["arm"] == "model", str(version), "v0"),
                      model_run_id=np.where(rows["arm"] == "model", run_id, None),
                      scored_at=pd.Timestamp(scored_at))
    out["game_date"] = pd.to_datetime(out["game_date"]).dt.date
    out["asof_date"] = pd.to_datetime(out["asof_date"]).dt.date
    out["espn_player_id"] = pd.to_numeric(out["espn_player_id"], errors="coerce").astype("Int64")
    out["nba_player_id"] = out["nba_player_id"].astype("int64")
    return out[COLUMNS]


# ---------------------------------------------------------------------------------------------- models

def check_champion(tags: dict, label: str) -> None:
    """Refuse a champion fit on another feature version than this code builds."""
    fv = tags.get("feature_version")
    if str(fv) != str(F.FEATURE_VERSION):
        raise RuntimeError(f"{label} was fit on features v{fv}, this code builds v{F.FEATURE_VERSION}: "
                           "rebuild/re-register before serving")


def load_champion(client=None):
    """(pyfunc model, version, run id) of fbb-projection@champion, after check_champion."""
    import mlflow

    from fbb.ml import pyfunc as P
    from fbb.ml import tracking

    if client is None:
        tracking.configure()
        client = mlflow.MlflowClient()
    mv = client.get_model_version_by_alias(P.MODEL_NAME, ALIAS)
    label = f"{P.MODEL_NAME}@{ALIAS} (v{mv.version})"
    check_champion(client.get_run(mv.run_id).data.tags, label)
    return mlflow.pyfunc.load_model(f"models:/{P.MODEL_NAME}/{mv.version}"), str(mv.version), mv.run_id


def v0_predictor(features_dir=F.OUT_DIR):
    """predict_v0 for projection_rows: the v0 bar fit on the feature table's training seasons (picked on valid)."""
    from fbb.ml import baseline as BL
    from fbb.ml import models as M

    path = features_dir / M.CURRENT
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run python -m fbb.ml.features first (the v0 bar is fit on it)")
    full = pd.read_parquet(path)
    bar, _ = B.v0_bar(full[full["split"].isin(["train", "valid"])].reset_index(drop=True))
    ps = F.load_player_seasons()
    return lambda build, rows: bar.predict(BL.inputs(build, ps).loc[rows.index])


def v0_or_none(features_dir=F.OUT_DIR, make=None):
    """v0_predictor, or None with a warning when it can't be built (the v0 rows are for the live comparison; the
    champion's rows are written regardless)."""
    try:
        return (make or v0_predictor)(features_dir)
    except Exception as e:                      # noqa: BLE001 (missing parquet, bad file, ...)
        print(f"warning: v0 rows skipped ({type(e).__name__}: {str(e)[:200]}); writing the champion's rows only")
        return None


# ---------------------------------------------------------------------------------------------- write

class PastAsOf(ValueError):
    """A write as of an earlier day than today or than the table's newest as-of day."""


def check_asof(asof, today, newest) -> None:
    """Refuse to overwrite served history: asof must be today (ET) or later, and not before the newest asof_date
    already in the table."""
    asof = pd.Timestamp(asof).date()
    if asof < pd.Timestamp(today).date():
        raise PastAsOf(f"as of {asof} is before today ({pd.Timestamp(today).date()}): past served projections are "
                       "history; use --dry-run for a backfill")
    if newest is not None and pd.notna(newest) and asof < pd.Timestamp(newest).date():
        raise PastAsOf(f"as of {asof} is before the newest as-of day in {TABLE} ({pd.Timestamp(newest).date()})")


def write(rows: pd.DataFrame, conn, asof, today=None) -> int:
    """Replace every row dated from `asof` on with `rows`, in one transaction (the table is created if new).
    Refuses an `asof` before today (ET) or before the table's newest asof_date (check_asof)."""
    from psycopg2.extras import execute_values

    today = today or dt.datetime.now(ET).date()

    values = [tuple(None if (v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA) else
                    (v.item() if hasattr(v, "item") else v) for v in r)
              for r in rows[COLUMNS].itertuples(index=False, name=None)]
    with conn:
        with conn.cursor() as cur:
            cur.execute(DDL.read_text(encoding="utf-8"))
            cur.execute(f"SELECT max(asof_date) FROM {TABLE}")
            check_asof(asof, today, (cur.fetchone() or [None])[0])      # raises: the transaction rolls back
            cur.execute(f"DELETE FROM {TABLE} WHERE game_date >= %s", (pd.Timestamp(asof).date(),))
            execute_values(cur, f"INSERT INTO {TABLE} ({', '.join(COLUMNS)}) VALUES %s", values, page_size=2000)
    return len(values)


# ---------------------------------------------------------------------------------------------- live comparison

def poisson_dev(y, mu) -> np.ndarray:
    y, mu = np.asarray(y, float), np.clip(np.asarray(mu, float), 1e-9, None)
    return 2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0) - (y - mu))


def compare_frame(proj: pd.DataFrame, actual: pd.DataFrame) -> pd.DataFrame:
    """Metrics per model_version on the rows every version has: P(plays) log loss / Brier on games his team played
    (played = a box score with minutes > 0), minutes MAE and mean Poisson deviance per stat on games he played.
    proj: table rows of finished dates; actual: core.player_games rows (nba_player_id, team, game_date, minutes,
    STATS). Last row per metric: 'diff' = model minus v0."""
    proj = proj.assign(game_date=pd.to_datetime(proj["game_date"]))
    act = actual.assign(game_date=pd.to_datetime(actual["game_date"]))
    played_team = set(zip(act["team"], act["game_date"]))
    proj = proj[[k in played_team for k in zip(proj["team"], proj["game_date"])]]
    n_versions = proj["model_version"].nunique()
    common = proj.groupby(["nba_player_id", "game_date"])["model_version"].transform("nunique") == n_versions
    proj = proj[common]
    if proj.empty:                              # no row every version has (e.g. two champions, never on one day)
        return pd.DataFrame()
    a = act.groupby(["nba_player_id", "game_date"], as_index=False)[["minutes", *STATS]].sum()
    df = proj.merge(a, on=["nba_player_id", "game_date"], how="left", suffixes=("", "_act"))
    df["played"] = (df["minutes_act"].fillna(0) > 0).astype(float)
    rows = []
    for version, g in df.groupby("model_version"):
        p = np.clip(g["p_play"].to_numpy(float), 1e-6, 1 - 1e-6)
        y = g["played"].to_numpy()
        on = g[g["played"] == 1]
        r = {"model_version": version, "rows": len(g), "played": int(y.sum()),
             "pplay_logloss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
             "pplay_brier": float(np.mean((p - y) ** 2)),
             "mae_minutes": float(np.mean(np.abs(on["minutes"] - on["minutes_act"]))) if len(on) else np.nan}
        r.update({f"dev_{s}": float(poisson_dev(on[f"{s}_act"], on[s]).mean()) if len(on) else np.nan for s in STATS})
        rows.append(r)
    out = pd.DataFrame(rows)
    models = out[out["model_version"] != "v0"]
    if len(models) == 1 and (out["model_version"] == "v0").any():
        m, v = models.iloc[0], out[out["model_version"] == "v0"].iloc[0]
        diff = {"model_version": "diff"} | {k: m[k] - v[k] for k in out.columns if k not in ("model_version", "rows",
                                                                                           "played")}
        out = pd.concat([out, pd.DataFrame([diff | {"rows": m["rows"], "played": m["played"]}])], ignore_index=True)
    return out


def newest_champion(proj: pd.DataFrame) -> pd.DataFrame:
    """Served rows of the newest champion's days plus v0's on those days: compare_frame compares one model with v0,
    so when the champion changed in the range only the newest one's days are kept (as the Model health tab does)."""
    version = proj["model_version"].astype(str)
    models = proj[version != "v0"]
    if models["model_version"].astype(str).nunique() <= 1:
        return proj
    newest = str(models.sort_values("game_date")["model_version"].iloc[-1])
    days = set(models.loc[models["model_version"].astype(str) == newest, "game_date"])
    print(f"the champion changed in this range: comparing v{newest}'s days only")
    return proj[version.isin([newest, "v0"]) & proj["game_date"].isin(days)]


def run_compare(asof, since=None, log: bool = True) -> pd.DataFrame:
    """compare_frame on every finished date before `asof` (from `since`), logged to MLflow (experiment backtests,
    tag kind=live)."""
    from fbb.db import read_sql

    lo = f"AND game_date >= '{pd.Timestamp(since).date()}'" if since else ""
    proj = read_sql(f"SELECT * FROM {TABLE} WHERE game_date < '{pd.Timestamp(asof).date()}' {lo}")
    if proj.empty:
        print(f"no served projections before {pd.Timestamp(asof).date()} yet")
        return pd.DataFrame()
    proj = newest_champion(proj)
    d0, d1 = pd.to_datetime(proj["game_date"]).min().date(), pd.to_datetime(proj["game_date"]).max().date()
    actual = read_sql(f"""
        SELECT nba_player_id, team, game_date, minutes, {', '.join(STATS)} FROM core.player_games
        WHERE season_type = 'Regular Season' AND game_date BETWEEN '{d0}' AND '{d1}'""")
    actual["minutes"] = pd.to_numeric(actual["minutes"], errors="coerce").fillna(0.0)
    table = compare_frame(proj, actual)
    print(f"served projections vs actuals, {d0} .. {d1}")
    print(table.round(4).to_string(index=False))
    if log and len(table):
        import mlflow

        from fbb.ml import tracking
        versions = sorted(set(table["model_version"]) - {"v0", "diff"})
        with tracking.start_run(LIVE_EXPERIMENT, run_name=f"live: fbb-projection v{','.join(versions)} vs v0 "
                                f"({d0}..{d1})", data_cutoff=d1, feature_version=F.FEATURE_VERSION,
                                tags={"kind": "live", "first_date": str(d0), "last_date": str(d1)}) as run:
            mlflow.log_params({"table": TABLE, "first_date": str(d0), "last_date": str(d1),
                               "versions": ",".join(versions)})
            mlflow.log_metrics({f"live.{r['model_version']}.{k}": float(v) for r in table.to_dict("records")
                                for k, v in r.items() if k != "model_version" and pd.notna(v)})
            mlflow.log_text(table.to_csv(index=False), "live/compare.csv")
        print(f"MLflow run {run.info.run_id} (experiment {LIVE_EXPERIMENT})")
    return table


def newest_box_score():
    """Newest regular-season game_date in core.player_games (None when empty)."""
    from fbb.db import read_sql
    d = read_sql("SELECT max(game_date) AS d FROM core.player_games WHERE season_type = 'Regular Season'")["d"].iloc[0]
    return None if pd.isna(d) else pd.Timestamp(d).date()


def window_tag(w: dict) -> str:
    """MLflow `window` tag of a Model health window: 'week 9', or 'days <start>..<end>' for a 7-day fallback."""
    return f"week {w['week']}" if w["week"] is not None else f"days {w['first_day']}..{w['last_day']}"


def logged_windows(client=None) -> set[str]:
    """`window` tags of the finished live runs in the live experiment."""
    if client is None:
        import mlflow

        from fbb.ml import tracking
        tracking.configure()
        client = mlflow.tracking.MlflowClient()
    exp = client.get_experiment_by_name(LIVE_EXPERIMENT)
    if exp is None:
        return set()
    runs = client.search_runs([exp.experiment_id], filter_string="tags.kind = 'live' and attributes.status = 'FINISHED'")
    return {r.data.tags["window"] for r in runs if r.data.tags.get("window")}


def log_window(w: dict) -> str:
    """One live run for a scored Model health window: metrics live.<version>.*, live.v0.*, live.diff.*."""
    import mlflow

    from fbb.ml import tracking
    tag = window_tag(w)
    names = {str(w["version"]): w["metrics"]["model"], "v0": w["metrics"]["v0"], "diff": w["metrics"]["diff"]}
    metrics = {f"live.{v}.{k}": float(x) for v, m in names.items() if m for k, x in m.items()
               if x is not None and pd.notna(x)}
    with tracking.start_run(LIVE_EXPERIMENT, run_name=f"live: fbb-projection v{w['version']} vs v0, {tag} "
                            f"({w['start']}..{w['end']})", data_cutoff=w["end"], feature_version=F.FEATURE_VERSION,
                            tags={"kind": "live", "window": tag, "first_date": str(w["start"]),
                                  "last_date": str(w["end"])}) as run:
        mlflow.log_params({"table": TABLE, "first_date": str(w["start"]), "last_date": str(w["end"]),
                           "versions": str(w["version"]), "windows": "analysis/model_health.py"})
        mlflow.log_metrics(metrics | {"live.rows": float(w["rows"]), "live.played": float(w["played"])})
    return run.info.run_id


def weekly_compare(today=None, client=None, payload=None, newest=newest_box_score, log=None) -> str:
    """Log each finished fantasy week's live comparison to MLflow once, tag window='week N': the same windows and
    numbers as the dashboard's Model health tab (analysis/model_health.py, which also keeps only the newest champion's
    days when the champion changed mid-week). fbb.refresh calls it on every run: logged weeks are skipped, missed ones
    catch up, and a week waits for a box score dated after its last game day (so late Sunday games are in).
    Returns what it did. payload / newest / log are for tests."""
    import model_health as MH                  # analysis/, on sys.path via fbb.ml.backtest

    today = pd.Timestamp(today or dt.datetime.now(ET).date()).date()
    pay = payload if payload is not None else MH.payload(config.current_season(today), today)
    last = newest()
    ready = [w for w in pay["windows"] if w["complete"] and last is not None and w["last_day"] < last]
    if not ready:
        return f"no finished week to log yet ({pay.get('note') or f'box scores through {last}'})"
    done = logged_windows(client)
    todo = [w for w in ready if window_tag(w) not in done]
    for w in todo:
        (log or log_window)(w)
    return f"logged {', '.join(map(window_tag, todo))}" if todo else f"{window_tag(ready[-1])} already logged"


# ---------------------------------------------------------------------------------------------- main

def score(asof=None, days: int = HORIZON, dry_run: bool = False, features_dir=F.OUT_DIR) -> pd.DataFrame:
    from fbb.ml import pyfunc as P

    asof = pd.Timestamp(asof or dt.datetime.now(ET).date()).normalize()
    season = config.current_season(asof.date())
    model, version, run_id = load_champion()
    predict_v0 = v0_or_none(features_dir)
    pg = F.load_player_games(first=season - 1, last=season)
    last_box = pd.to_datetime(pg.loc[pg["season"] == season, "game_date"]).max()
    if pd.notna(last_box) and (asof - last_box).days > 2:
        print(f"warning: the newest box score is {last_box.date()}, {(asof - last_box).days} days before {asof.date()}"
              " (run fbb.refresh first?)")
    sched = schedule_frame(load_schedule(season))
    rows = projection_rows(pg, F.load_player_seasons(), F.load_positions(), season, asof, days, sched,
                           lambda g: B.predict(model, g), predict_v0)
    rows = finish(rows, version, run_id, pd.Timestamp.now(tz="UTC"))
    n_players = rows["nba_player_id"].nunique()
    dates = sorted(rows["game_date"].unique())
    print(f"{P.MODEL_NAME}@{ALIAS} = v{version}: {len(rows):,} rows ({n_players} players, "
          f"{dates[0] if dates else '-'} .. {dates[-1] if dates else '-'}, versions "
          f"{', '.join(sorted(rows['model_version'].unique()))}), as of {asof.date()}")
    if dry_run:
        SAVE_DIR.mkdir(parents=True, exist_ok=True)
        out = SAVE_DIR / f"projections_{asof.date()}.parquet"
        rows.to_parquet(out, index=False)
        print(f"dry run: saved to {out.relative_to(config.ROOT)}, nothing written to {TABLE}")
    else:
        from fbb.db import get_conn
        conn = get_conn()
        try:
            n = write(rows, conn, asof)
        finally:
            conn.close()
        print(f"wrote {n:,} rows to {TABLE} (rows dated {asof.date()} on replaced)")
    return rows


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--asof", default=None, help="YYYY-MM-DD (default: today, US Eastern)")
    p.add_argument("--days", type=int, default=HORIZON, help=f"days of games to project (default {HORIZON})")
    p.add_argument("--dry-run", action="store_true", help="save to data/ml/projections/ instead of the database")
    p.add_argument("--compare", action="store_true", help="served projections vs actuals on finished dates (MLflow)")
    p.add_argument("--since", default=None, help="--compare: first date (default: all)")
    p.add_argument("--no-log", action="store_true", help="--compare: don't log to MLflow")
    p.add_argument("--weekly", action="store_true", help="log each finished fantasy week's comparison to MLflow once")
    a = p.parse_args(argv)
    if a.weekly:
        print(weekly_compare(a.asof))
        return 0
    if a.compare:
        run_compare(a.asof or dt.datetime.now(ET).date(), a.since, log=not a.no_log)
        return 0
    score(a.asof, a.days, a.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
