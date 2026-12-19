"""v0: today's projection method (analysis/daily_lineup.py) rebuilt from game logs. The bar the models must beat.

    python -m fbb.ml.baseline                    # evaluate on train + valid, log one MLflow run per variant
    python -m fbb.ml.baseline --no-log           # evaluate and print only

Per-game line (given he plays), as daily_lineup.per_game_line blends ESPN's splits:
- this season's average, weight SEASON_W, scaled by games played up to SEASON_FULL;
- the last RECENT_DAYS days, weight RECENT_W, scaled by games played up to RECENT_FULL;
- ESPN's projection, weight PROJ_W. ESPN projections have no history, so `projection` picks a stand-in:
  "none" drops the term (what daily_lineup does for a player ESPN doesn't project), "prior" uses last season's
  line in its place (ESPN's projection leans on last season, most of all early on);
- last season's average, weight PRIOR_W, added only while the weights above sum to less than PRIOR_BELOW.
The weights are renormalized over the terms present. Makes and attempts are blended separately, like
daily_lineup, so FG% and FT% follow from the line. Minutes are blended the same way (ESPN's MIN stat).
A player with no term at all (no game this season and no last season) gets the fallback line: the mean
line of such players in the training rows.

P(plays): daily_lineup uses ESPN's injury tag (PLAY_PROB). Tags have no history, so v0 is a naive availability
baseline instead, one of P_PLAY_METHODS, all fit on training rows:
- "share": his share of his last PLAY_WINDOW team games played, shrunk toward the base rate,
  (played + a * base) / (games + a);
- "prev": share played by whether he played his team's previous game (a lookup);
- "streak": share played by team games missed in a row going in, capped at STREAK_CAP (a lookup).
The bar uses whichever scores best on the validation season (fbb.ml.baseline picks it and logs all three).
The tool's real availability bar (PLAY_PROB on ESPN tags) can only be scored on seasons with tag snapshots.

The bar for a model is the better of the two `projection` versions on each metric (owner's call): V0Bar takes
each stat's line from the version with the lower validation ev_dev, the selection metric (fgm/fga and ftm/fta
as pairs, each half weighted equally; minutes by MAE), so it is one model that fbb.ml.evaluate.compare can test a new model against.

Everything is as of before tip-off: season and last-15-day sums cover earlier dates only; last season comes
from the box scores in the feature table (exact, all teams combined), or from data/nba_player_seasons.csv
for the first season of logs.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fbb.ml import features as F

STATS = list(F.BOX)                       # minutes + the counting stats + makes and attempts
SEASON_W, SEASON_FULL = 0.45, 15          # daily_lineup.BLEND ("00", 0.45, 15)
RECENT_W, RECENT_FULL = 0.25, 6           # daily_lineup.BLEND ("02", 0.25, 6)
RECENT_DAYS = 15                          # ESPN's "02" split: last 15 days
PROJ_W = 0.30                             # daily_lineup.BLEND ("10", 0.30, 0)
PRIOR_W, PRIOR_BELOW = 0.30, 0.6          # daily_lineup.PRIOR_SEASON_WEIGHT and its threshold
PLAY_WINDOW = 10                          # team games for the recent-played rate
P_PLAY_METHODS = ("share", "prev", "streak")
STREAK_CAP = 10                           # "streak" lookup: 10+ games missed share one cell
LOOKUP_PRIOR = 20.0                       # pseudo-rows of base rate in each lookup cell
PROJECTIONS = ("none", "prior")
SHRINK_GRID = (0.5, 1.0, 2.0, 4.0, 8.0)   # pseudo-games of base rate; picked on the training rows
CSV_COLUMNS = {"minutes": "MIN", "pts": "PTS", "reb": "REB", "ast": "AST", "stl": "STL", "blk": "BLK",
               "tov": "TOV", "fg3m": "FG3M", "fgm": "FGM", "fga": "FGA", "ftm": "FTM", "fta": "FTA"}
P_PLAY_EPS = 1e-4


# ---------------------------------------------------------------------------------------------- inputs

def inputs(df: pd.DataFrame, player_seasons: pd.DataFrame | None = None) -> pd.DataFrame:
    """What v0 reads for each row of the feature table, as of before tip-off (same index as df).

    szn_gp, szn_<stat>: games played and stat totals this season before this game.
    l15_gp, l15_<stat>: the same over the RECENT_DAYS days before the game date.
    prior_gp, prior_<stat>: last season's games played and per-game line (blank = no last season).
    play_n, play_k: his last PLAY_WINDOW team games (in his stints this season) and how many he played.
    miss_streak: team games missed in a row going in (blank = no earlier team game this season).
    Labels of rows not yet played (tonight, when serving) may be blank: they count as zeros, and a row's own
    labels never enter its inputs.
    """
    keys = ["nba_player_id", "season"]
    d = df[keys + ["game_date", "played"] + STATS].copy()
    d["game_date"] = pd.to_datetime(d["game_date"])
    d = d.sort_values(keys + ["game_date"], kind="stable")
    vals = d[["played"] + STATS].astype(float).fillna(0.0)
    by = [d[k] for k in keys]
    out = pd.DataFrame(index=d.index)

    tot = vals.groupby(by, sort=False).cumsum() - vals                       # strictly earlier rows
    out["szn_gp"] = tot["played"]
    for s in STATS:
        out[f"szn_{s}"] = tot[s]

    # last RECENT_DAYS days: rows i' < i of the same player-season dated on or after game_date - RECENT_DAYS.
    # One row per player and date, so row i itself (today) is never inside.
    grp = d[keys].astype("int64").to_numpy()
    starts = np.r_[0, np.flatnonzero((grp[1:] != grp[:-1]).any(axis=1)) + 1]
    ends = np.r_[starts[1:], len(d)]
    dates = d["game_date"].to_numpy()
    lo = np.empty(len(d), dtype=np.int64)
    for a, b in zip(starts, ends):                       # first row inside the window, per player-season
        lo[a:b] = a + np.searchsorted(dates[a:b], dates[a:b] - np.timedelta64(RECENT_DAYS, "D"), side="left")
    v = vals.to_numpy()
    before = np.vstack([np.zeros((1, v.shape[1])), np.cumsum(v, axis=0)])   # before[i] = totals of rows < i
    win = pd.DataFrame(before[np.arange(len(d))] - before[lo], index=d.index, columns=["played"] + STATS)
    out["l15_gp"] = win["played"]
    for s in STATS:
        out[f"l15_{s}"] = win[s]

    # his last PLAY_WINDOW team games: games played before this one, minus those before PLAY_WINDOW rows back
    k = tot["played"]
    out["play_k"] = k - k.groupby(by, sort=False).shift(PLAY_WINDOW).fillna(0.0)
    n = d.groupby(keys, sort=False).cumcount()
    out["play_n"] = n.clip(upper=PLAY_WINDOW).astype(float)
    last = (n + 1).where(vals["played"] == 1).groupby(by, sort=False).shift(1).groupby(by, sort=False).ffill()
    out["miss_streak"] = (n - last.fillna(0)).where(n > 0)

    prior = prior_lines(df, player_seasons)
    out = out.join(d[keys]).merge(prior, on=keys, how="left").set_index(out.index)
    return out.drop(columns=keys).reindex(df.index)


def prior_lines(df: pd.DataFrame, player_seasons: pd.DataFrame | None) -> pd.DataFrame:
    """Last season's games played and per-game line, keyed by the season it's used in. From the feature
    table's own box scores where last season is in it, else from the player-season file."""
    played = df[df["played"] == 1]
    box = played.groupby(["nba_player_id", "season"], as_index=False).agg(
        prior_gp=("played", "sum"), **{f"prior_{s}": (s, "sum") for s in STATS})
    for s in STATS:
        box[f"prior_{s}"] = box[f"prior_{s}"] / box["prior_gp"]
    box["season"] += 1
    if player_seasons is None:
        return box
    ps = player_seasons.rename(columns={"PLAYER_ID": "nba_player_id"})
    csv = pd.DataFrame({"nba_player_id": ps["nba_player_id"], "season": ps["season"] + 1, "prior_gp": ps["GP"],
                        **{f"prior_{s}": ps[c] for s, c in CSV_COLUMNS.items()}})
    in_box = set(box["season"] - 1)                       # seasons whose box scores are in the table
    csv = csv[~(csv["season"] - 1).isin(in_box) & (csv["prior_gp"] > 0)]
    return pd.concat([box, csv], ignore_index=True)


def streak_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """v0's miss_streak from feature-table columns: missed_streak where he has an earlier team game this season
    (played_prev filled), else blank. Equal to inputs()["miss_streak"] on rows of a full build (both count his
    team games in his stints of the season), so a model can apply v0's "streak" P(plays) to a few rows."""
    return pd.DataFrame({"miss_streak": df["missed_streak"].where(df["played_prev"].notna())}, index=df.index)


def streak_lookup(y, miss_streak) -> tuple[float, dict]:
    """(base rate, {cell: P(plays)}) of the "streak" lookup, as V0.fit sets it (y: played on its rows)."""
    y = np.asarray(y, float)
    base = float(y.mean())
    cells = V0.cells(pd.DataFrame({"miss_streak": np.asarray(miss_streak, float)}), "streak")
    g = pd.DataFrame({"cell": cells.to_numpy(), "y": y}).groupby("cell")["y"]
    k, n = g.sum(), g.count()
    return base, ((k + LOOKUP_PRIOR * base) / (n + LOOKUP_PRIOR)).to_dict()


# ---------------------------------------------------------------------------------------------- model

@dataclass
class V0:
    """The v0 projection. fit() sets the fallback line, base rate, shrinkage and lookups on training rows only;
    p_play_method is chosen afterwards on the validation season (p_play_choice), which can only flatter the bar."""
    projection: str = "none"
    p_play_method: str = "share"
    shrink: float = 2.0
    base_rate: float = 0.85
    fallback: dict = field(default_factory=dict)
    lookups: dict = field(default_factory=dict)      # method -> {cell: P(plays)}

    def weights(self, x: pd.DataFrame) -> pd.DataFrame:
        """Weight of each term per row (season, recent, projection, prior), before normalizing."""
        if self.projection not in PROJECTIONS:
            raise ValueError(f"projection must be one of {PROJECTIONS}")
        has_prior = x["prior_gp"].fillna(0) > 0
        w = pd.DataFrame(index=x.index)
        w["season"] = SEASON_W * (x["szn_gp"] / SEASON_FULL).clip(upper=1.0)
        w["recent"] = RECENT_W * (x["l15_gp"] / RECENT_FULL).clip(upper=1.0)
        w["projection"] = PROJ_W * has_prior if self.projection == "prior" else 0.0
        this_season = w["season"] + w["recent"] + w["projection"]
        w["prior"] = PRIOR_W * (has_prior & (this_season < PRIOR_BELOW))
        return w

    def line(self, x: pd.DataFrame) -> pd.DataFrame:
        """Per-game line given he plays: one column per stat in STATS."""
        w = self.weights(x)
        total = w.sum(axis=1)
        out = pd.DataFrame(index=x.index)
        szn_gp = x["szn_gp"].where(x["szn_gp"] > 0)
        l15_gp = x["l15_gp"].where(x["l15_gp"] > 0)
        for s in STATS:
            prior = x[f"prior_{s}"].fillna(0.0)
            num = (w["season"] * (x[f"szn_{s}"] / szn_gp).fillna(0.0)
                   + w["recent"] * (x[f"l15_{s}"] / l15_gp).fillna(0.0)
                   + (w["projection"] + w["prior"]) * prior)
            out[s] = (num / total.where(total > 0)).fillna(self.fallback.get(s, 0.0))
        return out

    @staticmethod
    def cells(x: pd.DataFrame, method: str) -> pd.Series:
        """Lookup cell per row: -1 = no earlier team game this season, else missed streak capped."""
        cap = 1 if method == "prev" else STREAK_CAP
        return x["miss_streak"].clip(upper=cap).fillna(-1).astype(int)

    def p_play(self, x: pd.DataFrame, method: str | None = None) -> pd.Series:
        method = method or self.p_play_method
        if method not in P_PLAY_METHODS:
            raise ValueError(f"p_play_method must be one of {P_PLAY_METHODS}")
        if method == "share":
            p = (x["play_k"] + self.shrink * self.base_rate) / (x["play_n"] + self.shrink)
        else:
            p = self.cells(x, method).map(self.lookups.get(method, {})).astype(float).fillna(self.base_rate)
        return p.clip(P_PLAY_EPS, 1 - P_PLAY_EPS).rename("p_play")

    def predict(self, x: pd.DataFrame) -> pd.DataFrame:
        """p_play and the line, one row per input row."""
        return pd.concat([self.p_play(x), self.line(x)], axis=1)

    def fit(self, df: pd.DataFrame, x: pd.DataFrame) -> "V0":
        """Fallback line, base rate and shrinkage from training rows (df and x share an index)."""
        from fbb.ml import evaluate as E

        no_info = self.weights(x).sum(axis=1) <= 0
        played = df["played"] == 1
        rows = df[played & no_info] if (played & no_info).sum() >= 20 else df[played]
        self.fallback = {s: float(rows[s].mean()) for s in STATS}
        pop = E.p_play_rows(df)
        y = df.loc[pop, "played"].to_numpy(float)
        self.base_rate = float(y.mean())
        losses = {}
        for a in SHRINK_GRID:
            self.shrink = a
            losses[a] = E.log_loss(y, self.p_play(x[pop], "share").to_numpy())
        self.shrink = min(losses, key=losses.get)
        xp = x[pop]
        for method in ("prev", "streak"):
            g = pd.DataFrame({"cell": self.cells(xp, method).to_numpy(), "y": y}).groupby("cell")["y"]
            k, n = g.sum(), g.count()
            self.lookups[method] = ((k + LOOKUP_PRIOR * self.base_rate) / (n + LOOKUP_PRIOR)).to_dict()
        return self

    def params(self) -> dict:
        return {"projection": self.projection, "p_play_method": self.p_play_method, "shrink": self.shrink, "base_rate": round(self.base_rate, 6),
                "season_w": SEASON_W, "season_full": SEASON_FULL, "recent_w": RECENT_W, "recent_full": RECENT_FULL,
                "recent_days": RECENT_DAYS, "proj_w": PROJ_W, "prior_w": PRIOR_W, "prior_below": PRIOR_BELOW,
                "play_window": PLAY_WINDOW, "streak_cap": STREAK_CAP, "lookup_prior": LOOKUP_PRIOR}


PAIRS = {"fgm": "fg", "fga": "fg", "ftm": "ft", "fta": "ft"}     # makes and attempts pick together


@dataclass
class V0Bar:
    """The v0 bar: each stat's line from the v0 version that scored better on it (pick: stat -> version)."""
    versions: dict
    pick: dict

    def predict(self, x: pd.DataFrame) -> pd.DataFrame:
        preds = {v: m.predict(x) for v, m in self.versions.items()}
        out = next(iter(preds.values()))[["p_play"]].copy()
        for s in STATS:
            out[s] = preds[self.pick[s]][s]
        return out

    @classmethod
    def from_reports(cls, versions: dict, reports: dict, split: str = "valid") -> "V0Bar":
        """Pick per stat on the split's headline rows: ev_dev_<stat> (a makes/attempts pair by the sum of each
        half relative to the best version's), mae_minutes for minutes."""
        head = {}
        for v in versions:
            t = reports[v][split]["table"]
            head[v] = t[t["slice"] == "headline"].set_index("metric")["mean"]

        def metric(s):
            return "mae_minutes" if s == "minutes" else f"ev_dev_{s}"

        def score(version, stats):
            return sum(head[version][metric(s)] / min(head[o][metric(s)] for o in versions) for s in stats)
        pick = {}
        for s in STATS:
            group = [o for o in STATS if PAIRS.get(o, o) == PAIRS.get(s, s)]
            pick[s] = min(versions, key=lambda v: score(v, group))
        return cls(versions=versions, pick=pick)

    def params(self) -> dict:
        first = next(iter(self.versions.values()))
        return {**{k: v for k, v in first.params().items() if k != "projection"},
                **{f"pick_{s}": v for s, v in self.pick.items()}}


def scored(df: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """The feature table with predictions as pred_<column>, the shape fbb.ml.evaluate reads."""
    return df.join(pred.add_prefix("pred_"))


# ---------------------------------------------------------------------------------------------- run

def p_play_choice(df: pd.DataFrame, x: pd.DataFrame, v0: V0, split: str = "valid") -> pd.DataFrame:
    """Log loss and Brier of each P(plays) method on the split's headline availability rows."""
    from fbb.ml import evaluate as E

    m = (df["split"] == split) & E.p_play_rows(df) & E.headline_rows(df)
    y = df.loc[m, "played"].to_numpy(float)
    rows = []
    for method in P_PLAY_METHODS:
        p = v0.p_play(x[m], method).to_numpy()
        rows.append({"method": method, "logloss": E.log_loss(y, p), "brier": float(np.mean((p - y) ** 2)),
                     "n": int(m.sum())})
    return pd.DataFrame(rows)


def bar_table(reports: dict[str, dict], split: str = "valid") -> pd.DataFrame:
    """The bar on `split`: per slice and metric, the better (lower) of the v0 versions, and which one it is."""
    t = pd.concat([r[split]["table"].assign(version=v) for v, r in reports.items()], ignore_index=True)
    t = t.dropna(subset=["mean"])
    best = t.loc[t.groupby(["slice", "metric"])["mean"].idxmin()]
    return best[["slice", "metric", "version", "mean", "lo", "hi", "n"]].reset_index(drop=True)


def build_bar(df: pd.DataFrame, x: pd.DataFrame, splits=("train", "valid"), boot: int | None = None):
    """Fit both v0 versions on the training rows, pick the P(plays) method and each stat's version on valid.

    Returns (versions, reports: version -> split -> evaluate() report, P(plays) method table, V0Bar). The picks
    read only means, so boot=0 gives the same bar quicker (fbb.ml.models does that); "valid" must be in splits.
    """
    from fbb.ml import evaluate as E

    boot = E.BOOT if boot is None else boot
    train = df["split"] == "train"
    v0s, reports, choice = {}, {}, None
    for projection in PROJECTIONS:
        v0 = V0(projection=projection).fit(df[train], x[train])
        if choice is None:                                 # P(plays) doesn't depend on the line version
            choice = p_play_choice(df, x, v0)
        v0.p_play_method = choice.loc[choice["logloss"].idxmin(), "method"]
        s = scored(df, v0.predict(x))
        v0s[projection] = v0
        reports[projection] = {sp: E.evaluate(s[s["split"] == sp], boot=boot) for sp in splits}
    return v0s, reports, choice, V0Bar.from_reports(v0s, reports)


def main(argv=None):
    import argparse
    from pathlib import Path

    from fbb.ml import evaluate as E

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--features", type=Path, default=F.OUT_DIR / f"features_v{F.FEATURE_VERSION}.parquet")
    p.add_argument("--no-log", action="store_true", help="don't log to MLflow")
    p.add_argument("--boot", type=int, default=E.BOOT, help="bootstrap resamples (dates x players)")
    a = p.parse_args(argv)

    df = pd.read_parquet(a.features)
    df = df[df["split"].isin(["train", "valid"])].reset_index(drop=True)   # the test season: models final-test only
    x = inputs(df, F.load_player_seasons())
    splits = ["train", "valid"]
    v0s, reports, choice, bar = build_bar(df, x, splits, boot=a.boot)
    print("P(plays) methods on valid headline availability rows:\n" + choice.round(4).to_string(index=False))
    for projection, v0 in v0s.items():
        print(f"\nv0 projection={projection}  p_play={v0.p_play_method}  shrink={v0.shrink}  "
              f"base_rate={v0.base_rate:.3f}")
        print(E.headline_table(reports[projection]).to_string())
    table = bar_table(reports)
    s = scored(df, bar.predict(x))
    reports["bar"] = {sp: E.evaluate(s[s["split"] == sp], boot=a.boot) for sp in splits}
    print(f"\nv0 bar (per-stat pick on valid: {bar.pick})")
    print(E.headline_table(reports["bar"]).to_string())
    if not a.no_log:
        runs = [(f"v0 ({k})", v, reports[k]) for k, v in v0s.items()] + [("v0 bar", bar, reports["bar"])]
        for name, model, report in runs:
            print("MLflow run:", log_run(name, model, df, x, report, a.features, a.boot, choice, table))


def log_run(name: str, model, df: pd.DataFrame, x: pd.DataFrame, report: dict, features_path, boot: int,
            p_play_choice: pd.DataFrame, bar: pd.DataFrame) -> str:
    import mlflow

    from fbb.ml import evaluate as E
    from fbb.ml import tracking
    from fbb.ml.pyfunc import V0PyFunc, pip_requirements

    cutoff = df["game_date"].max()
    cutoff = pd.Timestamp(cutoff).date().isoformat()
    method = model.p_play_method if isinstance(model, V0) else next(iter(model.versions.values())).p_play_method
    if isinstance(model, V0):
        espn = "no history: " + ("dropped" if model.projection == "none" else "last season stands in")
    else:
        espn = "no history: per stat, the better of dropped / last season on valid"
    tags = {"model": "v0-bar" if isinstance(model, V0Bar) else "v0", "espn_projection": espn,
            "p_play": f"naive availability baseline '{method}' (no injury-tag history)"}
    with tracking.start_run("projections", run_name=name, data_cutoff=cutoff,
                            feature_version=F.FEATURE_VERSION, tags=tags) as run:
        mlflow.log_params({**model.params(), "features": str(features_path.name),
                           "parquet_sha256": F.file_sha256(features_path), "boot": boot,
                           "p_play_min_ewm": E.P_PLAY_MIN_EWM, "p_play_pop": E.P_PLAY_POP})
        for split, rep in report.items():
            mlflow.log_metrics(E.metrics_dict(rep, split))
            mlflow.log_text(rep["table"].to_csv(index=False), f"eval/{split}_slices.csv")
            mlflow.log_text(rep["calibration"].to_csv(index=False), f"eval/{split}_calibration.csv")
            mlflow.log_figure(E.reliability_figure(rep["calibration"], f"{name} P(plays), {split}"),
                              f"eval/{split}_reliability.png")
        mlflow.log_text(p_play_choice.to_csv(index=False), "eval/p_play_methods_valid.csv")
        mlflow.log_text(bar.to_csv(index=False), "eval/v0_bar_valid.csv")
        example = x.dropna(subset=["prior_gp", "miss_streak"]).head(3)
        mlflow.pyfunc.log_model(name="model", python_model=V0PyFunc(model), input_example=example,
                                pip_requirements=pip_requirements())
    return run.info.run_id


if __name__ == "__main__":
    main()
