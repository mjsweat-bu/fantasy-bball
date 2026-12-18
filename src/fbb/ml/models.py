"""Phase 3 models: line = P(plays) x minutes x per-minute rates, HistGradientBoosting throughout.

    python -m fbb.ml.models ablate               # the feature/build comparisons, default HGB settings, logged
    python -m fbb.ml.models ablate --no-log      # print only
    python -m fbb.ml.models ablate --boot 200    # fewer bootstrap resamples (quicker, rougher intervals)

Components of Composite, each fit on the training seasons only:
- P(plays): HistGradientBoostingClassifier on the availability rows (fbb.ml.evaluate.p_play_rows). It never
  reads the same-day group (features.SAME_DAY_FEATURES, teammates out tonight): at serving that comes only
  from injury tags.
- minutes | plays: HistGradientBoostingRegressor, squared error (the mean), on games played.
- rates: per stat in features.RATE_STATS, a Poisson-loss regressor on stat / minutes weighted by minutes
  (a Poisson rate with minutes as the exposure), on games played. The line is minutes x rate.
- makes: fgm = fga x fg_pct_shrunk and ftm = fta x ft_pct_shrunk, the feature table's percentages shrunk
  toward last season (league average when blank). A fitted beta-binomial comes with tuning.
Missing values go to the trees as NaN (HGB routes them). Features are pre-binned (Binner: quantiles of all
training rows, close to HGB's own unweighted bins, which use a subsample of each model's rows): sklearn 1.9 bins weighted data with one weighted-percentile
call per cut point (~40 s per rate model on any row count); at most 255 distinct values per column takes HGB's
exact midpoint path instead, so the weighted rate models fit in seconds. Isotonic calibration of P(plays) and the minutes
quantiles come after these comparisons.

`ablate` (owner 2026-12-17: run before any tuning): one model per arm with default hyperparameters, each
scored on the validation season (2025) and compared against one reference build with
fbb.ml.evaluate.compare(ref=features_v4). The decision is the selection `score` on the headline slice
(negative = the second model better). Comparisons, each "b vs a":
- rotation cutoff 15 vs 10: the same feature list on the rot15 build (stint tails, return features and
  teammates out all use the cutoff).
- teammates_out with vs without: the "with" gain is an upper bound (box scores in training, tags at serving).
- race with vs without.
- the full model vs the v0 bar, for context.
The record is MLflow run 19e70a6b (2026-12-17), on the v4 builds with the earlier availability rows (min_ewm >= 10
only). The arms still read the v4 files, but a re-run uses the current evaluate.p_play_rows (param p_play_pop),
so its numbers differ slightly from that record.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fbb.ml import evaluate as E
from fbb.ml import features as F

SEED = 0
MAKES = {"fgm": ("fga", "fg_pct_shrunk", F.LEAGUE_FG), "ftm": ("fta", "ft_pct_shrunk", F.LEAGUE_FT)}
OUTPUTS = ["p_play", "minutes"] + E.COUNT_STATS
REFERENCE = "features_v4.parquet"
SAVE_DIR = F.OUT_DIR / "ablation"      # git-ignored (data/); results land here before MLflow
ARMS = {    # name -> (feature file in data/ml, feature groups left out)
    "full": (REFERENCE, ()),
    "rot15": ("features_v4_rot15.parquet", ()),
    "no_teammates_out": (REFERENCE, ("teammates_out",)),
    "no_race": (REFERENCE, ("race",)),
}
COMPARISONS = [  # (key, name, a, b): score < 0 means b is better; key names the MLflow metric and files
    ("rot15", "rotation cutoff 15 vs 10", "full", "rot15"),
    ("teammates_out", "teammates_out with vs without (upper bound)", "no_teammates_out", "full"),
    ("race", "race with vs without", "no_race", "full"),
    ("vs_v0_bar", "full model vs v0 bar", "v0_bar", "full"),
]


def feature_list(drop_groups=()) -> list[str]:
    unknown = set(drop_groups) - set(F.FEATURES)
    if unknown:
        raise ValueError(f"unknown feature groups {sorted(unknown)}")
    return [c for g, cols in F.FEATURES.items() if g not in drop_groups for c in cols]


MAX_BINS = 255           # HGB's default max_bins


@dataclass
class Binner:
    """Per column: quantile cut points from the rows given, computed as HGB does without weights (midpoints of the
    distinct values when there are at most MAX_BINS of them); transform maps a value to its bin number
    (x <= cut[i] -> bin i, HGB's rule), NaN stays NaN."""
    cuts: dict = field(default_factory=dict)

    def fit(self, x: pd.DataFrame) -> "Binner":
        q = np.linspace(0, 100, MAX_BINS + 1)[1:-1]
        for c in x:
            v = np.sort(x[c].to_numpy(float))
            v = v[~np.isnan(v)]
            u = np.unique(v)
            if len(u) <= MAX_BINS:
                self.cuts[c] = (u[:-1] + u[1:]) / 2
            else:
                self.cuts[c] = np.unique(np.percentile(v, q, method="averaged_inverted_cdf"))
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for c in x:
            v = x[c].to_numpy(float)
            b = np.searchsorted(self.cuts[c], v, side="left").astype(float)
            out[c] = np.where(np.isnan(v), np.nan, b)
        return pd.DataFrame(out, index=x.index)


@dataclass
class Composite:
    """P(plays) x minutes x rates. `hgb` holds extra keyword arguments for every HGB model (empty = defaults)."""
    features: list[str]
    hgb: dict = field(default_factory=dict)
    seed: int = SEED
    models: dict = field(default_factory=dict, repr=False)
    binner: Binner = field(default_factory=Binner, repr=False)

    @property
    def p_play_features(self) -> list[str]:
        return [c for c in self.features if c not in F.SAME_DAY_FEATURES]

    def _kw(self) -> dict:
        return {"random_state": self.seed, **self.hgb}

    def fit(self, df: pd.DataFrame) -> "Composite":
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

        self.binner = Binner().fit(df[self.features])
        xb = self.binner.transform(df[self.features])
        pop = E.p_play_rows(df)
        self.models["p_play"] = HistGradientBoostingClassifier(**self._kw()).fit(
            xb.loc[pop, self.p_play_features], df.loc[pop, "played"].astype(int))
        played = df[df["played"] == 1]
        if (played["minutes"] <= 0).any():
            raise ValueError("a played row has no minutes")
        x = xb.loc[played.index]
        self.models["minutes"] = HistGradientBoostingRegressor(**self._kw()).fit(x, played["minutes"])
        for s in F.RATE_STATS:
            self.models[s] = HistGradientBoostingRegressor(loss="poisson", **self._kw()).fit(
                x, played[s] / played["minutes"], sample_weight=played["minutes"])
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """p_play, minutes and the per-game line given he plays, one row per input row (same index)."""
        out = pd.DataFrame(index=df.index)
        x = self.binner.transform(df[self.features])
        out["p_play"] = self.models["p_play"].predict_proba(x[self.p_play_features])[:, 1]
        out["minutes"] = np.clip(self.models["minutes"].predict(x), 0.0, 48.0)
        for s in F.RATE_STATS:
            out[s] = out["minutes"] * self.models[s].predict(x)
        for mk, (att, pct, league) in MAKES.items():
            out[mk] = out[att] * df[pct].fillna(league).clip(0.0, 1.0)
        return out[OUTPUTS]

    def params(self) -> dict:
        return {"model": "composite-hgb", "n_features": len(self.features),
                "n_features_p_play": len(self.p_play_features), "seed": self.seed,
                "hgb": str(self.hgb or "defaults"), "minutes_loss": "squared_error", "rate_loss": "poisson",
                "makes": "attempts x shrunk pct (feature table)", "prebinned": f"quantiles, {MAX_BINS} bins",
                "early_stopping": str(self.hgb.get("early_stopping", "auto: on above 10k rows, random 10% of rows"))}


# ---------------------------------------------------------------------------------------------- ablation

def load(path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    return df[df["split"] != "live"].reset_index(drop=True)


def fit_arm(df: pd.DataFrame, drop_groups=(), hgb: dict | None = None) -> tuple[Composite, pd.DataFrame]:
    """Fit on the training seasons; return the model and the validation rows scored."""
    model = Composite(feature_list(drop_groups), hgb=dict(hgb or {})).fit(df[df["split"] == "train"])
    valid = df[df["split"] == "valid"]
    return model, valid.join(model.predict(valid).add_prefix("pred_"))


def v0_bar_scored(df: pd.DataFrame) -> pd.DataFrame:
    """The v0 bar (fbb.ml.baseline.build_bar, as logged by fbb.ml.baseline), validation rows scored."""
    from fbb.ml import baseline as B

    x = B.inputs(df, F.load_player_seasons())
    *_, bar = B.build_bar(df, x, splits=("valid",), boot=0)
    valid = df["split"] == "valid"
    return B.scored(df[valid], bar.predict(x[valid]))


def score_row(cmp: pd.DataFrame, slice_: str = "headline") -> pd.Series:
    return cmp[(cmp["slice"] == slice_) & (cmp["metric"] == "score")].iloc[0]


def summary_table(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per comparison: headline score with CI, and the per-category ev_dev differences."""
    rows = []
    for name, cmp in results.items():
        r = score_row(cmp)
        h = cmp[cmp["slice"] == "headline"].set_index("metric")["diff"]
        row = {"comparison": name, "score": r["diff"], "lo": r["lo"], "hi": r["hi"], "n": int(r["n"]),
               "b_better": bool(r["diff"] < 0), "ci_excludes_0": bool(r["hi"] < 0 or r["lo"] > 0)}
        row.update({f"d_ev_dev_{s}": h.get(f"ev_dev_{s}", np.nan) for s in E.COUNT_STATS})
        row.update({k: h.get(k, np.nan) for k in ("pplay_logloss", "mae_minutes")})
        rows.append(row)
    return pd.DataFrame(rows)


def ablate(features_dir=F.OUT_DIR, boot: int = E.BOOT, log: bool = True, arms=None, comparisons=None,
           save_dir=SAVE_DIR) -> dict:
    import time

    arms = ARMS if arms is None else arms
    comparisons = COMPARISONS if comparisons is None else comparisons
    frames = {f: load(features_dir / f) for f in {v[0] for v in arms.values()} | {REFERENCE}}
    ref = frames[REFERENCE]
    ref_valid = ref[ref["split"] == "valid"]
    fitted, scored, reports = {}, {}, {}
    for name, (fname, drop) in arms.items():
        t = time.time()
        fitted[name], scored[name] = fit_arm(frames[fname], drop)
        reports[name] = E.evaluate(scored[name], boot=boot)
        print(f"{name}: fit + evaluate {time.time() - t:.0f}s")
    if any("v0_bar" in c[2:] for c in comparisons):
        scored["v0_bar"] = v0_bar_scored(ref)
    results, keys = {}, {}
    for key, name, a, b in comparisons:
        keys[name] = key
        t = time.time()
        results[name] = E.compare(scored[a], scored[b], ref=ref_valid, boot=boot, allow_unmatched_headline=False)
        print(f"compare {name}: {time.time() - t:.0f}s, matched {results[name].attrs['matched']:,} rows")
    table = summary_table(results)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print("\nValidation season 2025, headline slice. score = mean relative ev_dev change over the 9 "
              "categories, b vs a (negative = b better), 95% CI from the date x player bootstrap:")
        print(table[["comparison", "score", "lo", "hi", "n", "b_better", "ci_excludes_0"]].round(4).to_string(index=False))
        print("\nev_dev differences per stat (b - a):")
        print(table[["comparison"] + [c for c in table if c.startswith("d_ev_dev_")]].round(4).to_string(index=False))
        print("\nHeadline metrics per arm (valid):")
        print(pd.concat({k: E.headline_table({"valid": r})["valid"] for k, r in reports.items()}, axis=1).to_string())
    out = {"fitted": fitted, "reports": reports, "results": results, "table": table, "keys": keys}
    if save_dir is not None:
        print("Saved:", save(out, save_dir))
    if log:
        try:
            print("MLflow parent run:", log_ablation(out, arms, features_dir, boot, ref))
        except Exception as e:      # the results are saved; don't lose them to a tracking-store error
            print(f"MLflow logging failed ({type(e).__name__}: {e}); results kept in memory"
                  + (f" and in {save_dir}" if save_dir is not None else ""))
    return out


def save(out: dict, save_dir) -> str:
    """The summary, each comparison and each arm's slice table as CSV in a new timestamped folder."""
    from pathlib import Path

    d = Path(save_dir) / pd.Timestamp.now().strftime("%Y%m%d-%H%M%S")
    d.mkdir(parents=True, exist_ok=True)
    out["table"].to_csv(d / "summary.csv", index=False)
    for name, cmp in out["results"].items():
        cmp.to_csv(d / f"compare_{out['keys'][name]}.csv", index=False)
    for name, rep in out["reports"].items():
        rep["table"].to_csv(d / f"valid_slices_{name}.csv", index=False)
    return str(d)


def log_ablation(out: dict, arms: dict, features_dir, boot: int, ref: pd.DataFrame) -> str:
    import mlflow

    from fbb.ml import tracking

    cutoff = pd.Timestamp(ref["game_date"].max()).date().isoformat()
    common = {"data_cutoff": cutoff, "feature_version": 4}     # the ablation was run on the v4 builds
    with tracking.start_run("projections", run_name="phase3 ablation (default HGB)",
                            tags={"model": "phase3-ablation", "decide_on": "valid headline score"},
                            **common) as parent:
        mlflow.log_params({"boot": boot, "reference": REFERENCE, "p_play_min_ewm": E.P_PLAY_MIN_EWM,
                           "p_play_pop": E.P_PLAY_POP,
                           "comparisons": "; ".join(out["results"])})
        for name, (fname, drop) in arms.items():
            model, rep = out["fitted"][name], out["reports"][name]
            with tracking.start_run("projections", run_name=f"ablation: {name}", nested=True,
                                    tags={"model": "composite-hgb", "arm": name}, **common):
                mlflow.log_params({**model.params(), "features": fname, "dropped_groups": ",".join(drop) or "none",
                                   "parquet_sha256": F.file_sha256(features_dir / fname), "boot": boot})
                mlflow.log_metrics(E.metrics_dict(rep, "valid"))
                mlflow.log_text(rep["table"].to_csv(index=False), "eval/valid_slices.csv")
                mlflow.log_text(rep["calibration"].to_csv(index=False), "eval/valid_calibration.csv")
        for name, cmp in out["results"].items():
            r, k = score_row(cmp), out["keys"][name]
            key = f"valid.headline.score_{k}"
            mlflow.log_metrics({key: r["diff"], f"{key}_lo": r["lo"], f"{key}_hi": r["hi"]})
            mlflow.log_text(cmp.to_csv(index=False), f"compare/{k}.csv")
        mlflow.log_text(out["table"].to_csv(index=False), "compare/summary.csv")
    return parent.info.run_id


def main(argv=None):
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    ab = sub.add_parser("ablate", help="feature/build comparisons with default HGB settings")
    ab.add_argument("--no-log", action="store_true", help="don't log to MLflow")
    ab.add_argument("--boot", type=int, default=E.BOOT, help="bootstrap resamples (dates x players)")
    ab.add_argument("--features-dir", type=Path, default=F.OUT_DIR)
    a = p.parse_args(argv)
    if a.cmd == "ablate":
        ablate(a.features_dir, boot=a.boot, log=not a.no_log)


if __name__ == "__main__":
    main()
