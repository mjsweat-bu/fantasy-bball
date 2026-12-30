"""Breakout alerts: free agents whose role is about to grow, scored daily into ml.breakout_alerts.

    python -m fbb.ml.breakout                 # score today's free agents and write the table (fbb.refresh runs this)
    python -m fbb.ml.breakout --dry-run       # print the list, write nothing
    python -m fbb.ml.breakout --grade         # how past lists did, once their 28 days are over
    python -m fbb.ml.breakout --lasting       # how many past listed players still mattered two seasons later, by age
    python -m fbb.ml.breakout --fit           # refit and re-test on past seasons, log to MLflow (fbb-breakout)

A breakout = over the next HORIZON (28) days he plays 8+ games, his minutes are up 4+ on his season average, and his
per-game 9-category value is at or above LINE_RANK (the 130th player of last season). Last season's pool is always the
value scale, so nothing from the season being scored leaks into it.

Who is scored: players on no roster in this league, with 5+ games this season and one in the last ACTIVE_DAYS days.
Only days with SETTLE_DAYS of season behind them and HORIZON days ahead are scored, as in training (in_season()).
Players ESPN has OUT (or on injured reserve, or suspended) are stored without a rank: they can't break out this week.

Model: a logistic regression on five inputs (INPUTS): value and minutes over his last five games and over the season,
and games played. COEF holds the fitted numbers, so scoring needs no model file. Training and scoring build the inputs
with the same function (inputs()) from box scores dated before the as-of day.

Age isn't an input: younger players on past lists didn't break out more often. They did matter for longer (LASTING, from
lasting()), and this is a dynasty league, so the page shows each player's age and long-term value next to the chance.

Teammates who are out are shown for context only: adding them to the model didn't improve it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys

import numpy as np
import pandas as pd

from fbb import config
from fbb.ml.score import ET

TABLE = "ml.breakout_alerts"
DDL = config.SQL_BUILD_DIR / "13_ml_breakout.sql"
EXPERIMENT = "fbb-breakout"
HORIZON, MIN_GAMES, MIN_MORE_MINUTES, LINE_RANK = 28, 8, 4.0, 130          # the label
SETTLE_DAYS = 21            # days into the season before the first list, as in training
MAX_LIST_AGE = 3            # days: the dashboard doesn't show an older list
FLAG_LISTS = 8              # graded lists before the health flag can go up
MIN_PLAYED, ACTIVE_DAYS, RECENT = 5, 7, 5                                   # who is scored; "last 5 games"
TOP = 10                                                                    # the list the tests graded
FIRST_SEASON, TEST_SEASONS = 2022, (2024, 2025, 2026)
CANT_PLAY = ("OUT", "INJURY_RESERVE", "SUSPENSION")
KEY_MINUTES = 20                                                            # a teammate whose absence frees minutes
LINE = {"pts": "PTS", "reb": "REB", "ast": "AST", "stl": "STL", "blk": "BLK", "tov": "TOV", "fg3m": "FG3M",
        "fgm": "FGM", "fga": "FGA", "ftm": "FTM", "fta": "FTA"}             # core.player_games -> trade_eval
BOX = ["minutes", *LINE]
INPUTS = ["l5_z", "td_z", "l5_minutes", "td_minutes", "n_td"]
MODEL_VERSION = "1"
# Fit 2026-12-22 by --fit on seasons 2022-2026 (15,765 free agent x Monday rows, 3.8% broke out). Tested on 2024-2026,
# each season by a model fit on earlier ones: 15.6% of each Monday's top 10 broke out vs 12.9% ranked by last-5 value
# (difference 95% interval +0.6 to +5.2 points; last-5 was ahead in 2026, 18.1% to 16.9%), 7.3% by season value and
# 3.7% at random; 30% were useful.
COEF = {"const": -2.4432, "l5_z": 0.062712, "td_z": 0.21539, "l5_minutes": 0.13331, "td_minutes": -0.11677,
        "n_td": 0.014978}
# --lasting on 2022-2024: share of listed players among the 156 best two seasons later (119, 58 and 69 players)
LASTING = [{"ages": "25 or younger", "share": 0.29}, {"ages": "26 to 28", "share": 0.17}, {"ages": "29 or older", "share": 0.06}]
TESTED = {"grew": 0.156, "useful": 0.30, "last5": 0.129, "random": 0.037}      # those shares, for the dashboard
COLUMNS = ["asof_date", "nba_player_id", "espn_player_id", "player_name", "team", "season", "rank", "chance", *INPUTS,
           "injury_status", "teammates_out", "model_version", "scored_at"]


def trade_eval():
    """analysis/trade_eval.py (the z-score value model), which lives outside the package."""
    path = str(config.ROOT / "analysis")
    if path not in sys.path:
        sys.path.append(path)
    import trade_eval as te
    return te


# ---------------------------------------------------------------------------------------------- inputs and label

def value_scale(season: int, seasons: pd.DataFrame | None = None):
    """(z-score pool of the season before, value of its LINE_RANK-th player). seasons: data/nba_player_seasons.csv."""
    te = trade_eval()
    A = pd.read_csv(te.AGES_CSV) if seasons is None else seasons
    rows, pool = te.zscore_season(A[A.season == season - 1], 20, te.CATS)
    return pool, float(rows.z9.nlargest(LINE_RANK).iloc[-1])


def z9(lines: pd.DataFrame, pool) -> pd.Series:
    te = trade_eval()
    return te.zrows(lines[list(LINE)].rename(columns=LINE), pool, te.CATS)["z9"]


def inputs(box: pd.DataFrame, asof, pool) -> pd.DataFrame:
    """One row per player (index nba_player_id) with 5+ games before `asof` and one in the last ACTIVE_DAYS days.
    box: one season's core.player_games rows. Games on or after `asof`, and games he didn't play, are never read."""
    asof = pd.Timestamp(asof)
    b = box[(box["game_date"] < asof) & (box["minutes"] > 0)].sort_values(["game_date", "nba_player_id"], kind="stable")
    g = b.groupby("nba_player_id")
    td = g[BOX].mean()
    l5 = b[g.cumcount(ascending=False) < RECENT].groupby("nba_player_id")[BOX].mean()
    out = pd.DataFrame({"l5_z": z9(l5, pool), "td_z": z9(td, pool), "l5_minutes": l5["minutes"],
                        "td_minutes": td["minutes"], "n_td": g.size(), "team": g["team"].last(),
                        "last_game": g["game_date"].max()})
    return out[(out["n_td"] >= MIN_PLAYED) & (out["last_game"] >= asof - pd.Timedelta(days=ACTIVE_DAYS))]


def outcomes(box: pd.DataFrame, X: pd.DataFrame, asof, pool, line: float) -> pd.DataFrame:
    """X plus what happened in the HORIZON days from `asof` on: n_fu, fu_minutes, fu_z, useful (8+ games at or above
    the line), grew (useful with minutes up 4+: the label)."""
    asof = pd.Timestamp(asof)
    b = box[(box["game_date"] >= asof) & (box["game_date"] < asof + pd.Timedelta(days=HORIZON)) & (box["minutes"] > 0)]
    g = b.groupby("nba_player_id")
    fu = g[BOX].mean()
    t = X.assign(n_fu=g.size().reindex(X.index).fillna(0).astype(int), fu_minutes=fu["minutes"].reindex(X.index),
                 fu_z=z9(fu, pool).reindex(X.index))
    t["useful"] = (t["n_fu"] >= MIN_GAMES) & (t["fu_z"] >= line)
    t["grew"] = t["useful"] & (t["fu_minutes"] >= t["td_minutes"] + MIN_MORE_MINUTES)
    return t


def chance(X: pd.DataFrame, coef: dict = COEF) -> np.ndarray:
    return 1 / (1 + np.exp(-(coef["const"] + sum(coef[c] * X[c].to_numpy(dtype=float) for c in INPUTS))))


# ---------------------------------------------------------------------------------------------- scoring

def load_box(season: int, read=None) -> pd.DataFrame:
    if read is None:
        from fbb.db import read_sql as read
    b = read(f"""SELECT nba_player_id, espn_player_id, player_name, team, game_date, {', '.join(BOX)}
                 FROM core.player_games WHERE season = {int(season)} AND season_type = 'Regular Season'""")
    b["game_date"] = pd.to_datetime(b["game_date"])
    b[BOX] = b[BOX].apply(pd.to_numeric, errors="coerce")
    return b


def load_pool(season: int, read=None) -> pd.DataFrame:
    """Every ESPN player with an NBA id: his fantasy team (null: free agent) and injury tag, as of the last refresh."""
    if read is None:
        from fbb.db import read_sql as read
    return read(f"""SELECT x.nba_player_id, p.player_id AS espn_player_id, p.player_name, r.team_id AS fantasy_team_id,
                           coalesce(r.injury_status, p.injury_status) AS injury_status
                    FROM core.players p JOIN ref.player_xwalk x ON x.espn_player_id = p.player_id
                    LEFT JOIN core.rosters r ON r.player_id = p.player_id AND r.season = {int(season)}
                    WHERE x.nba_player_id IS NOT NULL""")


def teammates_out(X: pd.DataFrame, pool: pd.DataFrame, box: pd.DataFrame, asof) -> pd.Series:
    """Per team, who is out and was playing KEY_MINUTES+ a game: 'Name (31 min), ...', most minutes first."""
    b = box[(box["game_date"] < pd.Timestamp(asof)) & (box["minutes"] > 0)].sort_values("game_date")
    g = b.groupby("nba_player_id")
    t = pd.DataFrame({"minutes": g["minutes"].mean(), "team": g["team"].last()}).join(
        pool.drop_duplicates("nba_player_id").set_index("nba_player_id")[["player_name", "injury_status"]])
    t = t[t["injury_status"].isin(CANT_PLAY) & (t["minutes"] >= KEY_MINUTES)].sort_values("minutes", ascending=False)
    names = (t["player_name"] + " (" + t["minutes"].round().astype(int).astype(str) + " min)").groupby(t["team"]).agg(", ".join)
    return X["team"].map(names)


def alerts(box: pd.DataFrame, pool: pd.DataFrame, asof, season: int, scale=None, coef: dict = COEF,
           scored_at=None) -> pd.DataFrame:
    """The table rows for `asof`: every scored free agent, best chance first. rank is null for players who can't play."""
    p, _ = scale or value_scale(season)
    X = inputs(box, asof, p)
    own = pool.drop_duplicates("nba_player_id").set_index("nba_player_id")
    X = X.join(own[["espn_player_id", "player_name", "fantasy_team_id", "injury_status"]], how="inner")
    X = X[X["fantasy_team_id"].isna()]
    X["chance"] = chance(X, coef)
    X = X.sort_values(["chance", "l5_z"], ascending=False)
    healthy = ~X["injury_status"].isin(CANT_PLAY)
    X["rank"] = healthy.cumsum().where(healthy).astype("Int64")
    X["teammates_out"] = teammates_out(X, pool, box, asof)
    return X.assign(asof_date=pd.Timestamp(asof).date(), season=season, model_version=MODEL_VERSION,
                    scored_at=scored_at or dt.datetime.now(dt.timezone.utc)).reset_index()[COLUMNS]


def write(rows: pd.DataFrame, conn, asof) -> int:
    """Replace the rows of `asof` in one transaction (the table is created if new). Earlier days stay: they are graded."""
    from psycopg2.extras import execute_values

    values = [tuple(None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in r)
              for r in rows[COLUMNS].itertuples(index=False, name=None)]
    with conn:
        with conn.cursor() as cur:
            cur.execute(DDL.read_text(encoding="utf-8"))
            cur.execute(f"DELETE FROM {TABLE} WHERE asof_date = %s", (pd.Timestamp(asof).date(),))
            execute_values(cur, f"INSERT INTO {TABLE} ({', '.join(COLUMNS)}) VALUES %s", values, page_size=1000)
    return len(values)


def in_season(asof, first, last) -> bool:
    """SETTLE_DAYS after the season's first day and with HORIZON days of it left: the days the model was trained on."""
    asof, first, last = (pd.Timestamp(d) for d in (asof, first, last))
    return first + pd.Timedelta(days=SETTLE_DAYS) <= asof <= last + pd.Timedelta(days=1 - HORIZON)


def season_days(season: int, read=None) -> tuple:
    """(first, last) day of the regular season."""
    if read is None:
        from fbb.db import read_sql as read
    r = read(f"SELECT min(game_date) AS first, max(game_date) AS last FROM ref.espn_scoring_dates WHERE season = {int(season)}")
    return r["first"].iloc[0], r["last"].iloc[0]


def score(dry_run: bool = False) -> pd.DataFrame | None:
    """Score today's (US Eastern) free agents. Always as of today: the rosters and injury tags are today's."""
    asof, season = dt.datetime.now(ET).date(), config.current_season()
    first, last = season_days(season)
    if not in_season(asof, first, last):
        print(f"breakout alerts: {asof} is too close to the start or end of the season ({first} to {last}), nothing scored")
        return None
    rows = alerts(load_box(season), load_pool(season), asof, season)
    show = rows[rows["rank"].le(TOP).fillna(False)]
    print(f"{len(rows)} free agents scored as of {asof}")
    print(show[["rank", "player_name", "team", "chance", "td_minutes", "l5_minutes", "td_z", "l5_z", "injury_status",
                "teammates_out"]].round(2).to_string(index=False))
    if not dry_run:
        from fbb.db import get_conn
        conn = get_conn()
        try:
            print(f"wrote {write(rows, conn, asof)} rows to {TABLE}")
        finally:
            conn.close()
    return rows


# ---------------------------------------------------------------------------------------------- grading

def grade(rows: pd.DataFrame, box: pd.DataFrame, today, scale) -> dict:
    """How the finished lists did. rows: ml.breakout_alerts of one season; box: its box scores. One list a week (the
    first day scored in each Monday-Sunday week), graded the day after its HORIZON days are over, when the last
    night's box scores are in. Per list: how many of the TOP
    came true (grew) and were useful, and the same for the TOP by last-5 value and for every ranked free agent.
    open: the lists still running, with how many of the TOP meet the minutes and value bars so far (an early read).
    flag: after FLAG_LISTS lists, fewer than half as many breakouts as the model expected."""
    pool, line = scale
    today = pd.Timestamp(today)
    days = pd.Series(pd.to_datetime(rows["asof_date"].unique())).sort_values()
    firsts = days.groupby(days - pd.to_timedelta(days.dt.weekday, unit="D")).min() if len(days) else days
    lists, due, still = [], [], []
    for D in firsts:
        ready = D + pd.Timedelta(days=HORIZON + 1)
        running = today < ready or box["game_date"].max() < D + pd.Timedelta(days=HORIZON - 1)
        x = rows[(pd.to_datetime(rows["asof_date"]) == D) & rows["rank"].notna()].set_index("nba_player_id")
        t = outcomes(box, x, D, pool, line)
        top, hot = t.nsmallest(TOP, "rank"), t.nlargest(TOP, "l5_z")
        if running:
            due.append(max(ready, today))
            pace = (top["fu_z"] >= line) & (top["fu_minutes"] >= top["td_minutes"] + MIN_MORE_MINUTES)
            still.append({"date": D.date(), "n": len(top), "played": int((top["n_fu"] > 0).sum()), "on_pace": int(pace.sum()),
                          "ready": due[-1].date()})
            continue
        lists.append({"date": D.date(), "n": len(top), "grew": int(top["grew"].sum()), "useful": int(top["useful"].sum()),
                      "expected": float(top["chance"].sum()), "last5_grew": int(hot["grew"].sum()), "all_n": len(t),
                      "all_grew": int(t["grew"].sum()), "names": sorted(top.loc[top["grew"], "player_name"])})
    keys = ("n", "grew", "useful", "expected", "last5_grew", "all_n", "all_grew")
    total = {k: sum(x[k] for x in lists) for k in keys} if lists else None
    return {"lists": lists, "total": total, "open": still, "flag_lists": FLAG_LISTS,
            "flag": len(lists) >= FLAG_LISTS and total["grew"] < total["expected"] / 2,
            "next_grade": min(due).date() if due else None}


def load_rows(season: int, read=None) -> pd.DataFrame:
    if read is None:
        from fbb.db import read_sql as read
    return read(f"SELECT * FROM {TABLE} WHERE season = {int(season)}")


def payload(season: int, today=None, read=None, read_file=None, scale=None) -> dict:
    """/api/breakouts: today's list (sql/analysis/dashboard_breakouts.sql) and how the finished ones did (grade()).
    An empty list and the reason in `note` when the table can't be read or has no rows. Never writes."""
    if read_file is None:
        from fbb.db import read_query as read_file
    out = {"as_of": None, "horizon": HORIZON, "top": TOP, "tested": TESTED | {"lasting": LASTING}, "players": [], "track": None,
           "track_note": None, "note": None}
    try:
        now = read_file("dashboard_breakouts.sql", season=season)
        past = load_rows(season, read)
    except Exception as e:                            # no table yet, no database, no network
        return {**out, "note": f"{TABLE} unavailable ({type(e).__name__})"}
    if past.empty:
        return {**out, "note": f"{TABLE} has no rows for {season} yet"}
    today = pd.Timestamp(today or dt.datetime.now(ET).date())
    as_of = pd.to_datetime(past["asof_date"]).max()
    out["as_of"] = as_of.date()
    if (today - as_of).days > MAX_LIST_AGE:
        out["note"] = f"the last list is from {as_of.date()} (none in the season's first {SETTLE_DAYS} or last {HORIZON} days)"
    else:
        out["players"] = now.astype(object).where(now.notna(), None).to_dict("records")
    try:                                              # a grading problem must not hide today's list
        out["track"] = grade(past, load_box(season, read), today, scale or value_scale(season))
    except Exception as e:                            # noqa: BLE001 (no value cache for last season, ...)
        out["track_note"] = f"couldn't grade the past lists ({type(e).__name__})"
    return out


# ---------------------------------------------------------------------------------------------- fit and test

def snapshots(box: pd.DataFrame, rostered: pd.DataFrame, season: int, scale) -> pd.DataFrame:
    """The training rows of one past season: every free agent x Monday, from 3 weeks in to HORIZON days before the end.
    rostered: game_date, nba_player_id on a roster that Monday (core.player_days)."""
    pool, line = scale
    start, end = box["game_date"].min(), box["game_date"].max()
    out = []
    for D, on in rostered.groupby("game_date"):
        if D < start + pd.Timedelta(days=21) or D + pd.Timedelta(days=HORIZON) > end + pd.Timedelta(days=1):
            continue
        X = inputs(box, D, pool)
        X = X[~X.index.isin(on["nba_player_id"])]
        out.append(outcomes(box, X, D, pool, line).assign(D=D, season=season))
    return pd.concat(out).reset_index()


def load_snapshots(seasons, read=None) -> pd.DataFrame:
    if read is None:
        from fbb.db import read_sql as read
    ros = read(f"""SELECT d.season, s.game_date, x.nba_player_id FROM core.player_days d
                   JOIN ref.espn_scoring_dates s USING (season, scoring_period)
                   JOIN ref.player_xwalk x ON x.espn_player_id = d.player_id
                   WHERE d.season IN ({', '.join(str(int(s)) for s in seasons)}) AND extract(isodow FROM s.game_date) = 1""")
    ros["game_date"] = pd.to_datetime(ros["game_date"])
    return pd.concat([snapshots(load_box(s, read), ros[ros["season"] == s], s, value_scale(s)) for s in seasons],
                     ignore_index=True)


def fit_model(t: pd.DataFrame, inputs_=INPUTS):
    """The sklearn pipeline: L2 logistic (C = 1) on standardized inputs."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500)).fit(
        t[list(inputs_)].astype(float), t["grew"].astype(int))


def coefficients(m) -> dict:
    """{const, one per input} on the inputs' own scale, from fit_model()'s pipeline (what chance() reads)."""
    sc, lr = m[0], m[-1]
    b = lr.coef_[0] / sc.scale_
    return {"const": float(lr.intercept_[0] - (b * sc.mean_).sum()),
            **{k: float(v) for k, v in zip(sc.feature_names_in_, b)}}


def fit(t: pd.DataFrame) -> dict:
    return coefficients(fit_model(t))


def probability_metrics(y, p) -> dict:
    """How good the chances are on every row, not only the top of the list. AUC and average precision read the order
    alone; log loss and Brier score also need the chances to be right (lower is better)."""
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

    y = np.asarray(y).astype(int)
    return {"logloss": float(log_loss(y, p, labels=[0, 1])), "brier": float(brier_score_loss(y, p)),
            "auc": float(roc_auc_score(y, p)), "avg_precision": float(average_precision_score(y, p))}


def evaluate(t: pd.DataFrame, test_seasons=TEST_SEASONS, boots: int = 4000, block: int = 4) -> dict:
    """Each test season scored by a model fit on earlier seasons only. Share of each Monday's top TOP that came true, by
    ranking, and the model minus last-5 value with a 95% interval from blocks of 4 Mondays within a season (their 28
    days overlap). all_rows: probability_metrics() over every test row for the model, a one-input model on last-5 value
    and a constant (the earlier seasons' breakout rate). predictions: the test rows with each one's chance."""
    p = []
    for s in test_seasons:
        past, x = t[t["season"] < s], t[t["season"] == s]
        p.append(x.assign(p=chance(x, fit(past)), p_last5=fit_model(past, ["l5_z"]).predict_proba(x[["l5_z"]].astype(float))[:, 1],
                          p_constant=past["grew"].mean()))
    p = pd.concat(p)
    wk = {}
    for name, col in (("model", "p"), ("last5", "l5_z"), ("season", "td_z")):
        top = p.sort_values(col, ascending=False).groupby("D").head(TOP)
        wk[name] = top.groupby("D")["grew"].mean()
        if name == "model":
            useful = float(top["useful"].mean())
    diff = wk["model"] - wk["last5"]
    rng, draws = np.random.default_rng(0), []
    for _, d in diff.groupby(p.groupby("D")["season"].first()):
        d = d.to_numpy()
        starts = rng.integers(0, len(d) - block + 1, (boots, int(np.ceil(len(d) / block))))
        draws.append(np.concatenate([d[starts + k] for k in range(block)], axis=1)[:, :len(d)])
    bs = np.concatenate(draws, axis=1).mean(1)
    bins = pd.cut(p["p"], [0, .02, .05, .1, .15, 1])
    all_rows = {k: probability_metrics(p["grew"], p[c]) for k, c in (("model", "p"), ("last5", "p_last5"), ("constant", "p_constant"))}
    for m in ("auc", "avg_precision"):                # a constant puts nobody in order
        del all_rows["constant"][m]
    return {"predictions": p, "all_rows": all_rows,
            "mondays": len(diff), "random": float(p["grew"].mean()), **{k: float(v.mean()) for k, v in wk.items()},
            "useful": useful, "diff": float(diff.mean()), "diff_lo": float(np.quantile(bs, .025)),
            "diff_hi": float(np.quantile(bs, .975)),
            "by_season": {k: {int(s): round(float(x), 3) for s, x in v.groupby(p.groupby("D")["season"].first()).mean().items()}
                          for k, v in wk.items()},
            "calibration": p.groupby(bins, observed=True).agg(n=("grew", "size"), said=("p", "mean"), was=("grew", "mean"))}


def lasting(t: pd.DataFrame, seasons: pd.DataFrame, later: int = 2) -> pd.DataFrame:
    """Did the listed players still matter `later` seasons on? One row per age group: n players (each once a season, if he
    made a Monday's TOP) and the share among the trade_eval.POOL best by 9-category value (20+ games) that season.
    t: load_snapshots(); seasons: data/nba_player_seasons.csv."""
    te = trade_eval()
    x = t.assign(chance=chance(t))
    x = x[x.groupby(["season", "D"])["chance"].rank(ascending=False, method="first") <= TOP]
    x = x.drop_duplicates(["season", "nba_player_id"]).merge(
        seasons[["PLAYER_ID", "season", "AGE"]], left_on=["nba_player_id", "season"], right_on=["PLAYER_ID", "season"])
    good = {(int(p), s - later) for s in {s + later for s in x["season"]}
            for p in te.zscore_season(seasons[seasons.season == s], 20, te.CATS)[0].nlargest(te.POOL, "z9").PLAYER_ID}
    x["still"] = [(int(p), s) in good for p, s in zip(x["PLAYER_ID"], x["season"])]
    ages = pd.cut(x["AGE"], [0, 25, 28, 99], labels=[g["ages"] for g in LASTING])
    return x.groupby(ages, observed=True)["still"].agg(["size", "mean"])


def run_fit(log: bool = True) -> dict:
    seasons = range(FIRST_SEASON, config.current_season())
    t = load_snapshots(seasons)
    ev, model = evaluate(t), fit_model(t)
    coef = coefficients(model)
    if not np.allclose(chance(t, coef), model.predict_proba(t[INPUTS].astype(float))[:, 1], atol=1e-9):
        raise RuntimeError("the coefficients don't reproduce the fitted model")
    print(f"{len(t):,} free agent x Monday rows, {t['grew'].mean():.1%} broke out")
    print(json.dumps({k: v for k, v in ev.items() if k not in ("calibration", "predictions")}, indent=1))
    print(ev["calibration"].round(3).to_string())
    print("COEF =", json.dumps({k: float(f"{v:.5g}") for k, v in coef.items()}))
    if log:
        import tempfile
        from pathlib import Path

        import mlflow

        from fbb.ml import tracking
        with tracking.start_run(EXPERIMENT, run_name="breakout: 5-input logistic", data_cutoff=str(t["D"].max().date()),
                                tags={"kind": "fit", "split": "forward by season"}) as run:
            mlflow.log_params({"horizon_days": HORIZON, "min_games": MIN_GAMES, "min_more_minutes": MIN_MORE_MINUTES,
                               "line_rank": LINE_RANK, "min_played": MIN_PLAYED, "active_days": ACTIVE_DAYS, "top": TOP,
                               "seasons": f"{seasons[0]}-{seasons[-1]}", "test_seasons": ",".join(map(str, TEST_SEASONS)),
                               "n_rows": len(t), "inputs": ",".join(INPUTS), "model_version": MODEL_VERSION})
            mlflow.log_metrics({k: v for k, v in ev.items() if isinstance(v, (int, float))} | {"base_rate": float(t["grew"].mean())}
                               | {f"{k}_{m}": v for k, d in ev["all_rows"].items() for m, v in d.items()})
            mlflow.log_text(json.dumps(coef, indent=2), "coefficients.json")
            mlflow.log_text(json.dumps(ev["by_season"], indent=2), "by_season.json")
            mlflow.log_text(ev["calibration"].to_csv(), "calibration.csv")
            mlflow.sklearn.log_model(model, name="model", input_example=t[INPUTS].head(2).astype(float),
                                     pyfunc_predict_fn="predict_proba")       # the chance, not a yes/no
            with tempfile.TemporaryDirectory() as tmp:
                for name, frame in (("training_rows", t), ("test_predictions", ev["predictions"])):
                    frame.to_parquet(Path(tmp) / f"{name}.parquet", index=False)
                    mlflow.log_artifact(str(Path(tmp) / f"{name}.parquet"), "data")
            print("MLflow run", run.info.run_id, f"({EXPERIMENT})")
    return {"coef": coef, "eval": ev}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="print the list, write nothing")
    ap.add_argument("--fit", action="store_true", help="refit on past seasons and print COEF (MLflow: fbb-breakout)")
    ap.add_argument("--no-log", action="store_true", help="--fit: no MLflow run")
    ap.add_argument("--grade", action="store_true", help="how the finished lists did")
    ap.add_argument("--lasting", action="store_true", help="past listed players still useful two seasons later, by age")
    a = ap.parse_args(argv)
    if a.lasting:
        seasons = pd.read_csv(trade_eval().AGES_CSV)
        done = [s for s in range(FIRST_SEASON, config.current_season() - 2)]        # two finished seasons after each
        print(lasting(load_snapshots(done), seasons).round(2).to_string())
    elif a.fit:
        run_fit(log=not a.no_log)
    elif a.grade:
        s = config.current_season()
        print(json.dumps(grade(load_rows(s), load_box(s), dt.datetime.now(ET).date(), value_scale(s)), indent=1, default=str))
    else:
        score(a.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
