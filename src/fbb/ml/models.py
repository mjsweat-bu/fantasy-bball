"""Phase 3 models: line = P(plays) x minutes x per-minute rates, HistGradientBoosting throughout.

    python -m fbb.ml.models ablate               # the feature/build comparisons, default HGB settings, logged
    python -m fbb.ml.models ablate --no-log      # print only
    python -m fbb.ml.models ablate --boot 200    # fewer bootstrap resamples (quicker, rougher intervals)
    python -m fbb.ml.models calibrate            # P(plays): raw vs isotonic on the current build, logged
    python -m fbb.ml.models minutes              # minutes distribution: residual vs quantile HGB, logged
    python -m fbb.ml.models makes                # make%: shrunk vs beta-binomial, logged
    python -m fbb.ml.models makes --loso         # make% leave-one-season-out check (no HGB, not logged)
    python -m fbb.ml.models stopping             # early stopping: grouped (players) vs sklearn's random rows, logged
    python -m fbb.ml.models refit                # final fit: refit at fixed n_iter vs grouped early stopping, logged
    python -m fbb.ml.models register             # fit on the training seasons, log, register fbb-projection (fbb.ml.pyfunc)
    python -m fbb.ml.models final-test --version 3   # deviance gate on the test season, once (guarded; fbb.ml.pyfunc)

Components of Composite, each fit on the training seasons only:
- P(plays): HistGradientBoostingClassifier on the availability rows (fbb.ml.evaluate.p_play_rows). It never
  reads the same-day group (features.SAME_DAY_FEATURES; empty since v7). Rows outside its population by
  construction, the biased stint first rows (evaluate.biased_first_rows: a debut, a new signing, the first game
  after a trade), get v0's "streak" P(plays) instead (p_play_fallback, fit on the same training rows): they need the
  meta columns FALLBACK_COLS at predict time.
- minutes | plays: HistGradientBoostingRegressor, squared error (the mean), on games played. The line uses this
  mean. Composite.minutes_dist adds a distribution as extra outputs minutes_p10 / _p50 / _p90 (MINUTES_QCOLS):
  "quantile": three quantile-loss regressors, sorted per row so they never cross; "quantile_cqr": the same with
  p10 / p90 widened (or narrowed) by one offset per tail, fit on leave-one-season-out predictions (conformalized
  quantile regression); "residual": the mean plus quantiles of leave-one-season-out residuals of the mean model,
  within RESID_BINS bins of the out-of-fold prediction. All are clipped to [MIN_PLAYED, MAX_MINUTES].
- rates: per stat in features.RATE_STATS, a Poisson-loss regressor on stat / minutes weighted by minutes
  (a Poisson rate with minutes as the exposure), on games played. The line is minutes x rate.
- makes: fgm = fga x make% and ftm = fta x make%. Composite.make_pct picks the make% per stat (one of MAKE_PCTS,
  or a dict {"fgm": ..., "ftm": ...}): "shrunk" = the feature table's fg/ft_pct_shrunk (this season's makes plus a
  fixed 100 FGA / 40 FTA of last season's %, league average when blank); "betabin" = the empirical-Bayes
  beta-binomial posterior mean (fit_make_prior / betabin_pct), which reads the MAKE_HISTORY columns from the feature
  table (features.MAKE_INPUTS, v6+: season-to-date makes and attempts before the game, last season's totals). A frame
  without them raises (require_make_history); they are never rebuilt from the frame's own rows, which at serving
  (a few dates) would silently give 0 attempts.
Missing values go to the trees as NaN (HGB routes them). Features are pre-binned (Binner: quantiles of all
training rows, close to HGB's own unweighted bins, which use a subsample of each model's rows): sklearn 1.9 bins weighted data with one weighted-percentile
call per cut point (~40 s per rate model on any row count); at most 255 distinct values per column takes HGB's
exact midpoint path instead, so the weighted rate models fit in seconds.
- Early stopping (Composite.stopping), the same for every HGB fit (P(plays), minutes, quantiles, rates and the
  leave-one-season-out fits): "refit" (default since 2026-12-18, roadmap item (e)) picks each fit's n_iter as
  "grouped" does, then refits that model on all of its rows (the held-out players included) with early stopping off
  and max_iter = fixed_n_iter(stopped n_iter, Composite.refit_mult = REFIT_MULT = 1.1); sklearn's n_iter_ counts the
  n_iter_no_change (10) patience trees after the best iteration, so the refit has ~1.2-1.6x the best iteration's trees,
  and it may exceed the stopping fit's max_iter (uncapped: pts 91 -> 101 at max_iter 100; a stop at the cap, flagged by
  n_iter_at_max on n_iter_stopped, still gets mult x the cap); each leave-one-season-out fold does the same within its own training seasons, so OOF predictions are
  built like the final model. "grouped" holds out whole players, ES_SHARE of the training frame's players
  drawn with the seed (Composite.val_players), as each model's early-stopping set (sklearn's X_val / y_val); their
  rows are left out of every HGB fit. They still enter the Binner's cut points (features only) and the make% prior
  (not an HGB, no early stopping). sklearn's own "auto" holds out a random 10% of rows above 10k rows, so a player's
  near-duplicate games sit on both sides and the validation loss is optimistic; kept as stopping="auto" to reproduce
  the runs made through commit 74d95ab (stopping="grouped", --stopping grouped, reproduces the runs from 77141b5
  through 6a28213, e.g. 0dc6a1f4 and the v6 refit) (the 2026-12-18 calibrate, minutes and makes runs all used it; the studies
  take --stopping auto). "off": every model runs max_iter. Per fit, fit_info and the MLflow params / metrics get
  n_iter_ (with "refit": the final fixed count, plus n_iter_stopped and the refit_mult param; the child run is tagged
  final_fit_early_stopping=off), the best iteration on the validation set and the loss gap between it and the last
  one (on a flat loss the stopping point is mostly noise), and the params a sha256 of the held-out player ids.
- P(plays) calibration (Composite.calibration): "none", or "isotonic": an isotonic map from the classifier's
  probability to the share played, fit on out-of-fold predictions (each training season predicted by a classifier
  fit on the others, leave-one-season-out); the classifier itself is then refit on every training season (as
  sklearn's CalibratedClassifierCV(ensemble=False), grouped by season). Calibrated values are clipped to
  [P_CLIP, 1 - P_CLIP]: isotonic can return exactly 0 or 1, and one such miss would make log loss infinite.

`ablate` (owner 2026-12-17: run before any tuning): one model per arm with default hyperparameters, each
scored on the validation season (2025) and compared against one reference build with
fbb.ml.evaluate.compare(ref=features_v4). The decision is the selection `score` on the headline slice
(negative = the second model better). Comparisons, each "b vs a":
- rotation cutoff 15 vs 10: the same feature list on the rot15 build (stint tails, return features and
  teammates out all use the cutoff).
- teammates_out with vs without: on v4 the group was same-day, so the "with" gain was an upper bound (box scores in
  training, tags at serving). Since v7 the group is lagged (known before tip-off) and this record no longer re-runs
  (ablate raises: its arms point at v4 builds, which lack v7's columns).
- race with vs without.
- the full model vs the v0 bar, for context.

`calibrate` (decision rule set 2026-12-18, before any result was seen): the same comparison on the current build,
raw vs isotonic P(plays) with everything else equal; isotonic is kept only if the valid headline `score` is below 0
AND the headline pplay_logloss difference is below 0 (the raw model is already well calibrated, so `score` alone
is close to a coin flip); otherwise raw, which is simpler. Brier, ECE and the reliability tables are diagnosis.
Also isotonic vs the v0 bar, for context. Result (MLflow run e72e56c2, 2026-12-18): isotonic lost on both, score
+0.23% [+0.08, +0.39], log loss 0.3386 vs 0.3374, ECE 0.012 vs 0.008, so the default stays "none".
`minutes` (decision rule set 2026-12-18, before any run; decide_minutes() applies it): residual, quantile and
quantile_cqr minutes_dist on the current build, valid headline played rows. The coverage check: [p10, p90] coverage
in COVER_OK and each tail share in TAIL_OK. Pick "quantile" iff its pinball_minutes is below residual's with the
95% CI upper bound below 0 AND it passes the coverage check; else "quantile_cqr" by the same test; else "residual"
if it passes the coverage check; else neither (report, no pick). Everything but minutes is fit identically in
every arm, so `score` must be exactly 0 (decide_minutes raises otherwise). Result (MLflow run ee30dc7d, 2026-12-18):
"residual", now the default. Quantile HGB pinball -0.4% vs residual, CI [-0.0124, +0.0009] touches 0 (CQR the same);
residual coverage 0.812, tails 0.099 / 0.089. The quantile models stopped at max_iter (100), so a sweep may revisit.
`makes` (decision rule set 2026-12-18, before any run; decide_makes() applies it): make% "shrunk" (the feature
table's fg/ft_pct_shrunk: this season's makes plus a fixed 100 FGA / 40 FTA of last season's league-shrunk %) vs
"betabin" (empirical-Bayes beta-binomial on the same information: this season's makes and attempts before the game
and last season's totals; a population Beta prior per ESPN position, last season's evidence added to it, and a drift
strength for talent change between seasons, all fit by marginal likelihood on the training player-seasons). Current
build, valid 2025 headline played rows, paired date x player bootstrap. Both arms share everything else, so every
headline metric but the MAKE_METRICS must be identical (decide_makes raises otherwise). Per stat, independently
(FG% via fgm, FT% via ftm): "betabin" iff the wse_<pct> difference (betabin - shrunk) is below 0 with its 95% CI
upper bound below 0, AND the dev_<makes> and ev_dev_<makes> differences are below 0 (point estimates: no regression
on the makes losses); else "shrunk" (a tie keeps the current, simpler estimate). Result (MLflow run 0c2519d2,
2026-12-18): "betabin" for both, now the default. wse_fg_pct -0.00019 [-0.00030, -0.00009] (-0.7%), wse_ft_pct
-0.00037 [-0.00061, -0.00014] (-0.8%); dev_fgm -0.0036, dev_ftm -0.0009, ev_dev_fgm -0.0011, ev_dev_ftm -0.0004 (all
below 0, CIs of the last three touch 0); score -0.004% (noise: 2 of 18 ev_dev terms). Fitted drift strengths 597 FGA
and 191 FTA (the fixed shrink uses 100 / 40), so last season counts for more; the gain is largest early in the season
and for players without a last season. Since features v6 the make% inputs come from the feature table (before, every
study rebuilt them with add_make_history; v6 equals that on every 2022-26 row).
Reproduced exactly from the clean commit (run f585c735). `makes --loso` (makes_loso, no HGB): the same comparison
with each training season held out (prior fit on the other two); betabin's wse is lower in every held-out season
for both stats (-0.4% to -0.7%); only 2023 FT%'s CI touches 0.
`refit` (rule set 2026-12-18, before the run): the final-fit procedure ("refit") vs the grouped early-stopped
model of the `stopping` study (its "grouped" arm, which reproduces run 0dc6a1f4); a procedure change, kept unless
clearly worse (valid headline score > 0 with the CI lower bound > 0 goes to the owner). Also refit vs the v0 bar.
`stopping` (rule set 2026-12-18, before the run): sklearn's random-row early stopping ("auto") vs held-out players
("grouped"), default model otherwise; a correctness fix, kept unless the valid headline score is clearly worse (> 0
with the CI lower bound > 0). Also grouped vs the v0 bar, and the quantile / quantile_cqr minutes arms under grouped
stopping (diagnosis only, the minutes rule is not re-run); per-fit n_iter_ is logged, but on this flat loss it is
mostly noise. Result (MLflow run c290a0bf, 2026-12-18, from an uncommitted tree; the rule and the result landed in
the same commit): kept by the correctness rule; no detectable difference (+0.12% [-0.16, +0.39]); up to +0.39% worse
is not excluded. "auto" reproduced the earlier runs exactly; the quantile p10 model still stops at max_iter (100).
Reproduced from the clean commit 77141b5: run 0dc6a1f4 (summary.csv identical to c290a0bf's; data/ml/stopping/20261218-114854).
The record is MLflow run 19e70a6b (2026-12-17), on the v4 builds with the earlier availability rows (min_ewm >= 10
only). The arms still read the v4 files, but a re-run uses the current evaluate.p_play_rows (param p_play_pop)
and the current Composite defaults (betabin make%), so its numbers (fgm/ftm too) differ slightly from that record.
The v4 files predate the make% inputs (features v6), so a re-run raises until the arms point at v6 builds
(e.g. `python -m fbb.ml.features --rotation-min 10 --no-log` for the 10-minute arm).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fbb.ml import baseline as B
from fbb.ml import evaluate as E
from fbb.ml import features as F

SEED = 0
MAKES = {"fgm": ("fga", "fg_pct_shrunk", F.LEAGUE_FG), "ftm": ("fta", "ft_pct_shrunk", F.LEAGUE_FT)}
MAKE_PCTS = ("shrunk", "betabin")
MAKE_HISTORY = {mk: {"szn_m": f"mk_szn_{mk}", "szn_a": f"mk_szn_{att}", "prev_m": f"mk_prev_{mk}",
                     "prev_a": f"mk_prev_{att}"} for mk, (att, *_) in MAKES.items()}
MAKE_HISTORY_COLS = [c for cols in MAKE_HISTORY.values() for c in cols.values()]
FALLBACK_COLS = ["stint_game_no", "extended", "head_eligible"]   # meta columns the P(plays) fallback reads
if set(MAKE_HISTORY_COLS) != set(F.MAKE_INPUT_COLUMNS):
    raise ImportError("models.MAKE_HISTORY_COLS and features.MAKE_INPUT_COLUMNS disagree")
KAPPA_BOUNDS = (2.0, 1e5)   # beta prior strengths (pseudo-attempts) searched in this range
MU_BOUNDS = (0.05, 0.98)    # ... and per-position prior means
MAKE_STATS = {"fgm": "fg_pct", "ftm": "ft_pct"}       # makes -> the percentage category they set
MAKE_METRICS = {f"wse_{p}" for p in MAKE_STATS.values()} | {f"{k}_{m}" for m in MAKE_STATS for k in ("dev", "ev_dev")}
MAKES_KEY = "makes_betabin"                             # the makes study's comparison key (betabin vs shrunk)
OUTPUTS = ["p_play", "minutes"] + E.COUNT_STATS
P_CLIP = 1e-3            # calibrated P(plays) stays inside [P_CLIP, 1 - P_CLIP]
CALIBRATIONS = ("none", "isotonic")
MINUTES_DISTS = ("none", "residual", "quantile", "quantile_cqr")
MINUTES_Q = {f"minutes_{k}": q for k, q in E.MINUTES_Q.items()}
MINUTES_QCOLS = list(MINUTES_Q)
RESID_BINS = 10          # residual arm: bins of out-of-fold predicted minutes
MIN_BIN_ROWS = 100       # ... a smaller bin uses the pooled residual quantiles
MAX_MINUTES = 48.0
MIN_PLAYED = 1.0         # quantiles are for games played: at least a minute
COVER_OK = (0.77, 0.83)  # minutes study: [p10, p90] coverage accepted (target 0.80)
TAIL_OK = (0.07, 0.13)   # ... and each tail share (target 0.10)
STOPPINGS = ("refit", "grouped", "auto", "off")   # Composite.stopping (early stopping of every HGB fit)
REFIT_MULT = 1.1             # "refit": the final fit runs ceil(REFIT_MULT x the early-stopped n_iter), no stopping
ES_GROUP = "nba_player_id"   # grouped early stopping holds out whole players ...
ES_SHARE = 0.1               # ... this share of the training frame's players
REFERENCE = "features_v4.parquet"
SAVE_DIR = F.OUT_DIR / "ablation"      # git-ignored (data/); results land here before MLflow
ARMS = {    # name -> (feature file in data/ml, feature groups left out[, Composite keyword arguments])
    "full": (REFERENCE, ()),
    "rot15": ("features_v4_rot15.parquet", ()),
    "no_teammates_out": (REFERENCE, ("teammates_out",)),
    "no_race": (REFERENCE, ("race",)),
}
COMPARISONS = [  # (key, name, a, b): score < 0 means b is better; key names the MLflow metric and files
    ("rot15", "rotation cutoff 15 vs 10", "full", "rot15"),
    ("teammates_out", "teammates_out with vs without (v4: same-day, an upper bound)", "no_teammates_out", "full"),
    ("race", "race with vs without", "no_race", "full"),
    ("vs_v0_bar", "full model vs v0 bar", "v0_bar", "full"),
]
CURRENT = f"features_v{F.FEATURE_VERSION}.parquet"
CAL_ARMS = {"raw": (CURRENT, ()), "isotonic": (CURRENT, (), {"calibration": "isotonic"})}
CAL_COMPARISONS = [
    ("isotonic", "P(plays) isotonic vs raw", "raw", "isotonic"),
    ("vs_v0_bar", "isotonic model vs v0 bar", "v0_bar", "isotonic"),
]
MIN_ARMS = {"residual": (CURRENT, (), {"minutes_dist": "residual"}),
            "quantile": (CURRENT, (), {"minutes_dist": "quantile"}),
            "quantile_cqr": (CURRENT, (), {"minutes_dist": "quantile_cqr"})}
MIN_COMPARISONS = [("minutes_quantile", "minutes quantile HGB vs residual quantiles", "residual", "quantile"),
                   ("minutes_quantile_cqr", "minutes quantile HGB + CQR vs residual quantiles", "residual",
                    "quantile_cqr")]
MAKE_ARMS = {"shrunk": (CURRENT, (), {"make_pct": "shrunk", "minutes_dist": "none"}),
             "betabin": (CURRENT, (), {"make_pct": "betabin", "minutes_dist": "none"})}
MAKE_COMPARISONS = [(MAKES_KEY, "make% beta-binomial vs shrunk", "shrunk", "betabin"),
                    ("vs_v0_bar", "betabin model vs v0 bar", "v0_bar", "betabin")]
STOP_ARMS = {"auto": (CURRENT, (), {"stopping": "auto"}),
             "grouped": (CURRENT, (), {"stopping": "grouped"}),
             "grouped_quantile": (CURRENT, (), {"stopping": "grouped", "minutes_dist": "quantile"}),
             "grouped_cqr": (CURRENT, (), {"stopping": "grouped", "minutes_dist": "quantile_cqr"})}
STOP_COMPARISONS = [("stopping_grouped", "early stopping on held-out players vs random rows", "auto", "grouped"),
                    ("vs_v0_bar", "grouped model vs v0 bar", "v0_bar", "grouped"),
                    ("minutes_quantile", "minutes quantile HGB vs residual (grouped)", "grouped", "grouped_quantile"),
                    ("minutes_quantile_cqr", "minutes quantile HGB + CQR vs residual (grouped)", "grouped",
                     "grouped_cqr")]
REFIT_ARMS = {"grouped": (CURRENT, (), {"stopping": "grouped"}),
              "refit": (CURRENT, (), {"stopping": "refit"})}
REFIT_COMPARISONS = [("refit", "refit at fixed n_iter (no stopping) vs grouped early stopping", "grouped", "refit"),
                     ("vs_v0_bar", "refit model vs v0 bar", "v0_bar", "refit")]
PREDICT_ONLY = ("make_pct",)   # Composite options that don't change the fit: arms differing only here share one fit
STUDIES = {  # name -> settings for ablate(); "ablate" is the 2026-12-17 record on the v4 builds
    "ablate": {"reference": REFERENCE, "arms": ARMS, "comparisons": COMPARISONS, "save_dir": SAVE_DIR,
               "run_name": "phase3 ablation (default HGB)", "model_tag": "phase3-ablation", "feature_version": 4,
               "decide_on": "valid headline score"},
    "calibrate": {"reference": CURRENT, "arms": CAL_ARMS, "comparisons": CAL_COMPARISONS,
                  "save_dir": F.OUT_DIR / "calibration", "run_name": "phase3 P(plays) calibration",
                  "model_tag": "phase3-calibration", "feature_version": F.FEATURE_VERSION,
                  "decide_on": "valid headline score < 0 and pplay_logloss diff < 0"},
    "minutes": {"reference": CURRENT, "arms": MIN_ARMS, "comparisons": MIN_COMPARISONS,
                "save_dir": F.OUT_DIR / "minutes", "run_name": "phase3 minutes distribution",
                "model_tag": "phase3-minutes", "feature_version": F.FEATURE_VERSION, "decide": "decide_minutes",
                "decide_on": "valid headline pinball_minutes vs residual (CI < 0) + [p10, p90] coverage check"},
    "makes": {"reference": CURRENT, "arms": MAKE_ARMS, "comparisons": MAKE_COMPARISONS,
              "save_dir": F.OUT_DIR / "makes", "run_name": "phase3 make% beta-binomial", "model_tag": "phase3-makes",
              "feature_version": F.FEATURE_VERSION, "decide": "decide_makes", "makes_diag": True,
              "diff_metrics": sorted(MAKE_METRICS),
              "decide_on": "per stat: valid headline wse_<pct> diff < 0 (CI < 0), dev and ev_dev of the makes < 0"},
    "stopping": {"reference": CURRENT, "arms": STOP_ARMS, "comparisons": STOP_COMPARISONS,
                 "save_dir": F.OUT_DIR / "stopping", "run_name": "phase3 early stopping (grouped holdout)",
                 "model_tag": "phase3-stopping", "feature_version": F.FEATURE_VERSION,
                 "diff_metrics": ["pplay_logloss", "mae_minutes", "pinball_minutes", "cover_minutes_80"],
                 "decide_on": "correctness fix, kept unless clearly worse: grouped vs auto valid headline score > 0 "
                              "with CI lower bound > 0 goes to the owner; quantile arms are diagnosis only"},
    "refit": {"reference": CURRENT, "arms": REFIT_ARMS, "comparisons": REFIT_COMPARISONS,
              "save_dir": F.OUT_DIR / "refit", "run_name": "phase3 final refit (fixed n_iter, no stopping)",
              "model_tag": "phase3-refit", "feature_version": F.FEATURE_VERSION,
              "diff_metrics": ["pplay_logloss", "mae_minutes", "pinball_minutes", "cover_minutes_80"],
              "decide_on": "procedure change, kept unless clearly worse: refit vs grouped valid headline score > 0 "
                           "with CI lower bound > 0 goes to the owner"},
}


def holdout_players(players, seed: int, share: float = ES_SHARE) -> np.ndarray:
    """The early-stopping players: round(share x distinct players) of them (at least one, never all), drawn with
    the seed from the sorted distinct ids, so the same players and seed give the same set."""
    u = np.unique(np.asarray(players))
    if len(u) < 2:
        raise ValueError("grouped early stopping needs at least two players")
    n = min(max(int(round(share * len(u))), 1), len(u) - 1)
    return np.sort(np.random.default_rng(seed).choice(u, n, replace=False))


def fixed_n_iter(stopped: int, mult: float = REFIT_MULT) -> int:
    """The refit's tree count: ceil(mult x the early-stopped n_iter), at least 1. Rounded to 9 decimals before the
    ceiling, so 1.1 x 50 is 55 (the float 55.000000000000007 would give 56)."""
    return max(1, math.ceil(round(mult * int(stopped), 9)))


def val_players_sha(players) -> str:
    """sha256 of the sorted held-out player ids (comma-joined integers): a redraw (new build or data) changes it."""
    import hashlib

    ids = ",".join(str(int(v)) for v in np.sort(np.asarray(players)))
    return hashlib.sha256(ids.encode()).hexdigest()


def _hgb_default(name: str):
    import inspect

    from sklearn.ensemble import HistGradientBoostingRegressor

    return inspect.signature(HistGradientBoostingRegressor).parameters[name].default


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


# ---------------------------------------------------------------------------------------------- make%

def require_make_history(df: pd.DataFrame, what: str = "make_pct 'betabin'") -> pd.DataFrame:
    """df unchanged if it has the MAKE_HISTORY columns (features v6+), else ValueError. They are as-of columns built
    from the whole history by features.build; rebuilding them from a frame's own rows would silently give 0
    attempts whenever earlier rows are missing (serving a few dates), so there is no fallback."""
    missing = [c for c in MAKE_HISTORY_COLS if c not in df]
    if missing:
        raise ValueError(f"{what} needs the MAKE_HISTORY columns {missing}: a feature table from features v6+ "
                         f"(python -m fbb.ml.features) carries them")
    return df


def _prior_group(position) -> np.ndarray:
    """Prior group per row: ESPN position 1-5, 0 when blank or anything else."""
    p = pd.Series(position, dtype=float).round()
    return np.where(p.isin([1, 2, 3, 4, 5]), p, 0).astype(int)


def _prior_mean_strength(prior: dict, group, prev_m, prev_a) -> tuple[np.ndarray, np.ndarray]:
    """Each row's Beta prior for this season's make%: mean mu_i = (prev_m + mu_g k0) / (prev_a + k0), last season's
    makes added to the position prior; strength k_i from adding the variances of last season's estimate and of the
    drift between seasons: 1 / (k_i + 1) = 1 / (k0 + prev_a + 1) + 1 / (k1 + 1)."""
    mu_g = pd.Series(np.asarray(group)).map(prior["mu"]).fillna(prior["mu_pooled"]).to_numpy(float)
    pm = np.nan_to_num(np.asarray(prev_m, float))
    pa = np.nan_to_num(np.asarray(prev_a, float))
    k0, k1 = prior["kappa0"], prior["kappa1"]
    mu = (pm + mu_g * k0) / (pa + k0)
    k = 1.0 / (1.0 / (k0 + pa + 1.0) + 1.0 / (k1 + 1.0)) - 1.0
    return mu, k


def fit_make_prior(made, att, prev_m, prev_a, group) -> dict:
    """Empirical-Bayes beta-binomial prior for one make%, fit on player-season totals (training rows only).

    Model: a player's make% this season p ~ Beta(mu_i k_i, (1 - mu_i) k_i) (_prior_mean_strength), his makes ~
    Binomial(attempts, p). The position means mu_g, the population strength k0 and the drift strength k1 maximize
    the beta-binomial marginal likelihood of the season totals (player-seasons with no attempts carry no
    information and are skipped). Also fit with one pooled mean, for the position grouping's likelihood gain."""
    from scipy.optimize import minimize
    from scipy.special import betaln, expit, logit

    y, n = np.asarray(made, float), np.asarray(att, float)
    keep = n > 0
    y, n, pm, pa = y[keep], n[keep], np.asarray(prev_m, float)[keep], np.asarray(prev_a, float)[keep]
    g = np.asarray(group)[keep]
    groups = sorted(set(g.tolist()))
    pooled = float(y.sum() / n.sum())

    def fit(gs):
        idx = np.searchsorted(gs, g) if len(gs) > 1 else np.zeros(len(g), int)

        def nll(theta):
            prior = {"mu": dict(enumerate(expit(theta[:-2]))), "mu_pooled": pooled,
                     "kappa0": np.exp(theta[-2]), "kappa1": np.exp(theta[-1])}
            mu, k = _prior_mean_strength(prior, idx, pm, pa)
            a, b = mu * k, (1 - mu) * k
            return -(betaln(y + a, n - y + b) - betaln(a, b)).mean()     # per player-season: a well-scaled step

        lk = [np.log(KAPPA_BOUNDS)] * 2
        lm = [tuple(logit(MU_BOUNDS))] * len(gs)
        x0 = np.r_[np.full(len(gs), logit(pooled)), np.log(100.0), np.log(100.0)]
        r = minimize(nll, x0, method="L-BFGS-B", bounds=lm + lk)
        return r, expit(r.x[:-2])

    r, mus = fit(groups)
    r1, _ = fit([0])
    out = {"mu": dict(zip(groups, mus.tolist())), "mu_pooled": pooled, "kappa0": float(np.exp(r.x[-2])),
           "kappa1": float(np.exp(r.x[-1])), "loglik": float(-r.fun * len(y)), "loglik_pooled": float(-r1.fun * len(y)),
           "n": int(keep.sum()), "converged": int(r.success), "converged_pooled": int(r1.success)}
    if not np.isfinite(r.fun):      # a line-search stop on a flat optimum (strength at its bound) is kept and logged
        raise RuntimeError(f"make prior fit failed: {r.message}")
    return out


def betabin_pct(prior: dict, group, szn_m, szn_a, prev_m, prev_a) -> np.ndarray:
    """Posterior mean make% per row: (this season's makes before the game + mu_i k_i) / (attempts + k_i)."""
    mu, k = _prior_mean_strength(prior, group, prev_m, prev_a)
    return (np.nan_to_num(np.asarray(szn_m, float)) + mu * k) / (np.nan_to_num(np.asarray(szn_a, float)) + k)


def player_season_totals(df: pd.DataFrame, mk: str) -> pd.DataFrame:
    """One row per player-season of df: makes and attempts of the season, last season's totals, prior group."""
    att = MAKES[mk][0]
    h = MAKE_HISTORY[mk]
    g = df.groupby(["nba_player_id", "season"], sort=False)
    t = g.agg(made=(mk, "sum"), att=(att, "sum"), prev_m=(h["prev_m"], "first"), prev_a=(h["prev_a"], "first"),
              position=("position", "first"))
    return t.assign(group=_prior_group(t["position"]))


@dataclass
class Composite:
    """P(plays) x minutes x rates. `hgb` holds extra keyword arguments for every HGB model (empty = defaults);
    `calibration` is the P(plays) calibration, one of CALIBRATIONS; `minutes_dist` the minutes distribution, one of
    MINUTES_DISTS ("none": no quantile outputs); `make_pct` the make% per stat, one of MAKE_PCTS for both or a dict
    {"fgm": ..., "ftm": ...}. The beta-binomial priors are fit whenever the frame has the MAKE_HISTORY columns, so
    make_pct can change after fit (it is used by predict only). `stopping` is the early stopping of every HGB fit, one
    of STOPPINGS (module docstring), refit_mult the "refit" multiplier; with "grouped" or "refit", val_players holds
    the early-stopping players after fit."""
    features: list[str]
    hgb: dict = field(default_factory=dict)
    calibration: str = "none"
    minutes_dist: str = "residual"
    make_pct: str | dict = "betabin"
    stopping: str = "refit"
    refit_mult: float = REFIT_MULT
    seed: int = SEED
    p_play_fallback: str = "v0_streak"
    models: dict = field(default_factory=dict, repr=False)
    fit_info: dict = field(default_factory=dict, repr=False)     # n_iter_ per model, OOF diagnostics
    binner: Binner = field(default_factory=Binner, repr=False)
    val_players: np.ndarray | None = field(default=None, repr=False)

    @property
    def p_play_features(self) -> list[str]:
        """The P(plays) classifier's columns: the ones it was fit on (a model fit before v7 left out that version's
        same-day group), else the features minus features.SAME_DAY_FEATURES."""
        fitted = getattr(self.models.get("p_play"), "feature_names_in_", None)
        if fitted is not None:
            return list(fitted)
        return [c for c in self.features if c not in F.SAME_DAY_FEATURES]

    def _kw(self) -> dict:
        kw = {"random_state": self.seed, **self.hgb}
        if self.stopping != "auto":
            kw["early_stopping"] = self.stopping == "grouped"     # "refit": the final fit never stops
        return kw

    def _check_stopping(self):
        if self.stopping not in STOPPINGS:
            raise ValueError(f"stopping must be one of {STOPPINGS}, not {self.stopping!r}")
        owned = {"early_stopping"} | ({"validation_fraction"} if self.stopping != "auto" else set())
        bad = sorted(owned & set(self.hgb))
        if bad:
            raise ValueError(f"set early stopping with Composite.stopping, not hgb {bad}")
        m = self.refit_mult
        ok = isinstance(m, (int, float)) and not isinstance(m, bool) and math.isfinite(m) and m >= 1
        if self.stopping == "refit" and not ok:
            raise ValueError(f"refit_mult must be a number >= 1, not {self.refit_mult!r}")

    def _fit_hgb(self, est, x: pd.DataFrame, y: pd.Series, key: str, val, sample_weight=None):
        """Fit one HGB model; record its n_iter_ as fit_info["n_iter.<key>"] and, when it had a validation set, the
        best iteration (argmax of validation_score_, 0 = before the first tree) as "best_iter.<key>" and the loss gap
        between the best and the last iteration as "loss_gap.<key>" (>= 0; sklearn keeps the trees after the best).
        With stopping "grouped", the rows where val is True (the early-stopping players' rows, aligned with x) are its
        validation set and stay out of the fit; otherwise every row is fit (sklearn's own early stopping for
        "auto"). With "refit", a copy of est is first fit as "grouped" (its n_iter_ -> "n_iter_stopped.<key>", and
        the best iteration / loss gap from it), then est itself on every row of x with early stopping off and
        max_iter = fixed_n_iter(stopped, refit_mult) ("n_iter.<key>"). Only x's rows are ever seen: the caller's
        frame (the training seasons, or an OOF fold's training seasons) picks n_iter."""
        stop = est
        if self.stopping in ("grouped", "refit"):
            from sklearn.base import clone

            val = np.asarray(val, bool)
            if val.all() or not val.any():
                raise ValueError(f"{key}: grouped early stopping needs fit and held-out rows "
                                 f"({int(val.sum())} of {len(val)} rows held out)")
            sw = None if sample_weight is None else np.asarray(sample_weight, float)
            if self.stopping == "refit":
                stop = clone(est).set_params(early_stopping=True)
            stop.fit(x[~val], y[~val], sample_weight=None if sw is None else sw[~val],
                     X_val=x[val], y_val=y[val], sample_weight_val=None if sw is None else sw[val])
            if self.stopping == "refit":
                self.fit_info[f"n_iter_stopped.{key}"] = int(stop.n_iter_)
                est.set_params(early_stopping=False, max_iter=fixed_n_iter(stop.n_iter_, self.refit_mult))
                est.fit(x, y, sample_weight=sw)
        else:
            est.fit(x, y, sample_weight=sample_weight)
        self.fit_info[f"n_iter.{key}"] = int(est.n_iter_)
        score = np.asarray(getattr(stop, "validation_score_", []), float)
        if len(score):          # scoring "loss": the negative validation loss per iteration
            best = int(np.argmax(score))
            self.fit_info[f"best_iter.{key}"] = best
            self.fit_info[f"loss_gap.{key}"] = float(score[best] - score[-1])
        return est

    def make_methods(self) -> dict[str, str]:
        m = dict(self.make_pct) if isinstance(self.make_pct, dict) else dict.fromkeys(MAKES, self.make_pct)
        if set(m) != set(MAKES) or not set(m.values()) <= set(MAKE_PCTS):
            raise ValueError(f"make_pct must be one of {MAKE_PCTS} or a dict of them for {sorted(MAKES)}, "
                             f"not {self.make_pct!r}")
        return m

    def fit(self, df: pd.DataFrame) -> "Composite":
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

        if self.calibration not in CALIBRATIONS:
            raise ValueError(f"calibration must be one of {CALIBRATIONS}, not {self.calibration!r}")
        if self.minutes_dist not in MINUTES_DISTS:
            raise ValueError(f"minutes_dist must be one of {MINUTES_DISTS}, not {self.minutes_dist!r}")
        self._check_stopping()
        methods = self.make_methods()
        has_history = set(MAKE_HISTORY_COLS) <= set(df.columns)
        if "betabin" in methods.values():
            require_make_history(df)
        if not df.index.is_unique:
            raise ValueError("fit needs a frame with a unique index")
        self.fit_info = {}
        self.models.pop("p_play", None)     # p_play_features reads a fitted classifier's columns: not the last fit's
        self.val_players = (holdout_players(df[ES_GROUP], self.seed) if self.stopping in ("grouped", "refit")
                            else None)
        held = (df[ES_GROUP].isin(self.val_players) if self.val_players is not None
                else pd.Series(False, index=df.index))
        if self.val_players is not None:
            self.fit_info.update({"stopping.val_players": len(self.val_players),
                                  "stopping.val_row_share": float(held.mean())})
        self.binner = Binner().fit(df[self.features])
        xb = self.binner.transform(df[self.features])
        pop = E.p_play_rows(df)
        xp, yp = xb.loc[pop, self.p_play_features], df.loc[pop, "played"].astype(int)
        self.models["p_play"] = self._fit_hgb(HistGradientBoostingClassifier(**self._kw()), xp, yp, "p_play",
                                              held[pop])
        self.models.pop("p_play_fallback", None)
        if self.p_play_fallback == "v0_streak":
            if not set(FALLBACK_COLS) <= set(df.columns):
                raise ValueError(f"p_play_fallback 'v0_streak' needs columns {FALLBACK_COLS}")
            base, lookup = B.streak_lookup(yp, B.streak_inputs(df.loc[pop])["miss_streak"])
            self.models["p_play_fallback"] = {"base_rate": base, "lookup": lookup}
        elif self.p_play_fallback != "none":
            raise ValueError(f"p_play_fallback must be 'v0_streak' or 'none', not {self.p_play_fallback!r}")
        self.models.pop("p_play_cal", None)
        if self.calibration == "isotonic":
            self.models["p_play_cal"] = self._fit_isotonic(xp, yp, df.loc[pop, "season"], held[pop])
        played = df[df["played"] == 1]
        if (played["minutes"] <= 0).any():
            raise ValueError("a played row has no minutes")
        x = xb.loc[played.index]
        val = held.loc[played.index]
        y, season = played["minutes"], played["season"]
        self.models["minutes"] = self._fit_hgb(HistGradientBoostingRegressor(**self._kw()), x, y, "minutes", val)
        for k in ["minutes_resid", "minutes_cqr"] + MINUTES_QCOLS:
            self.models.pop(k, None)
        if self.minutes_dist in ("quantile", "quantile_cqr"):
            for k, q in MINUTES_Q.items():
                self.models[k] = self._fit_hgb(self._quantile_model(q), x, y, k, val)
        if self.minutes_dist == "quantile_cqr":
            self.models["minutes_cqr"] = self._fit_cqr(x, y, season, val)
        elif self.minutes_dist == "residual":
            self.models["minutes_resid"] = self._fit_residual(x, y, season, val)
        for s in F.RATE_STATS:
            self.models[s] = self._fit_hgb(HistGradientBoostingRegressor(loss="poisson", **self._kw()), x,
                                           played[s] / played["minutes"], s, val, sample_weight=played["minutes"])
        self.models.pop("make_prior", None)
        if has_history:
            self.models["make_prior"] = {}
            for mk in MAKES:
                t = player_season_totals(df, mk)
                pr = fit_make_prior(t["made"], t["att"], t["prev_m"], t["prev_a"], t["group"])
                self.models["make_prior"][mk] = pr
                self.fit_info.update({f"make_prior.{mk}.{k}": pr[k] for k in ("kappa0", "kappa1", "loglik",
                                                                               "loglik_pooled", "n", "converged")})
                self.fit_info.update({f"make_prior.{mk}.mu_pos{g}": v for g, v in pr["mu"].items()})
        return self

    def make_pct_pred(self, df: pd.DataFrame, mk: str, method: str | None = None) -> np.ndarray:
        """make% per row for makes column mk by `method` (default: this model's make_pct for mk)."""
        att, pct, league = MAKES[mk]
        method = method or self.make_methods()[mk]
        if method == "shrunk":
            return df[pct].fillna(league).clip(0.0, 1.0).to_numpy(float)
        if "make_prior" not in self.models:
            raise ValueError("make_pct 'betabin': no prior was fit (fit on a frame with the MAKE_HISTORY columns)")
        require_make_history(df)
        h = MAKE_HISTORY[mk]
        return betabin_pct(self.models["make_prior"][mk], _prior_group(df["position"]), df[h["szn_m"]], df[h["szn_a"]],
                           df[h["prev_m"]], df[h["prev_a"]])

    def _fit_isotonic(self, x: pd.DataFrame, y: pd.Series, season: pd.Series, val):
        """Isotonic map fit on leave-one-season-out predictions of the training rows (no row scores itself)."""
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.isotonic import IsotonicRegression

        seasons = sorted(season.unique())
        if len(seasons) < 2:
            raise ValueError("isotonic calibration needs at least two training seasons")
        oof = np.full(len(y), np.nan)
        val = np.asarray(val, bool)
        for s in seasons:
            fold = (season == s).to_numpy()        # the left-out season
            m = self._fit_hgb(HistGradientBoostingClassifier(**self._kw()), x[~fold], y[~fold], f"oof_p_play.{s}",
                              val[~fold])
            oof[fold] = m.predict_proba(x[fold])[:, 1]
        return IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(oof, y.to_numpy())

    def _quantile_model(self, q: float):
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(loss="quantile", quantile=q, **self._kw())

    def _oof(self, x: pd.DataFrame, y: pd.Series, season: pd.Series, make, what: str, val) -> np.ndarray:
        """Leave-one-season-out predictions of the training rows by models from make(), early-stopped as every fit
        (val: the early-stopping players' rows); n_iter_ into fit_info."""
        seasons = sorted(season.unique())
        if len(seasons) < 2:
            raise ValueError(f"{what} needs at least two training seasons")
        oof = np.full(len(y), np.nan)
        val = np.asarray(val, bool)
        for s in seasons:
            fold = (season == s).to_numpy()        # the left-out season
            m = self._fit_hgb(make(), x[~fold], y[~fold], f"oof_{what}.{s}", val[~fold])
            oof[fold] = m.predict(x[fold])
        return oof

    def _fit_residual(self, x: pd.DataFrame, y: pd.Series, season: pd.Series, val) -> dict:
        """Residual quantiles of the minutes mean model: out-of-fold predictions (leave-one-season-out), cut into
        RESID_BINS bins by quantiles of the OOF prediction; per bin the MINUTES_Q quantiles of minutes - OOF. A bin
        with fewer than MIN_BIN_ROWS rows (ties can leave one empty) uses the pooled residual quantiles."""
        from sklearn.ensemble import HistGradientBoostingRegressor

        oof = np.clip(self._oof(x, y, season, lambda: HistGradientBoostingRegressor(**self._kw()), "mean", val),
                      0.0, MAX_MINUTES)
        edges = np.unique(np.quantile(oof, np.linspace(0, 1, RESID_BINS + 1)[1:-1]))
        b = np.searchsorted(edges, oof, side="right")
        resid = y.to_numpy(float) - oof
        levels = list(MINUTES_Q.values())
        pooled = np.quantile(resid, levels)
        table = np.array([np.quantile(resid[b == i], levels) if (b == i).sum() >= MIN_BIN_ROWS else pooled
                          for i in range(len(edges) + 1)])
        self.fit_info["oof_mae.mean"] = float(np.abs(resid).mean())
        return {"edges": edges, "table": table}

    def _fit_cqr(self, x: pd.DataFrame, y: pd.Series, season: pd.Series, val) -> dict:
        """Conformalized quantile regression, one offset per tail: leave-one-season-out p10 / p90 predictions; lo is
        the (1 - 0.1) quantile of p10 - minutes, hi the (1 - 0.1) quantile of minutes - p90 (asymmetric CQR, so each
        tail targets its own share). p10 - lo and p90 + hi then have about 10% of OOF rows outside on each side."""
        yv = y.to_numpy(float)
        out = {}
        for k, side in (("minutes_p10", "lo"), ("minutes_p90", "hi")):
            q = MINUTES_Q[k]
            oof = self._oof(x, y, season, lambda: self._quantile_model(q), k, val)
            tail = min(q, 1 - q)
            score = oof - yv if side == "lo" else yv - oof
            out[side] = float(np.quantile(score, 1 - tail))
            self.fit_info[f"cqr.{side}"] = out[side]
            self.fit_info[f"oof_tail.{k}"] = float(((yv < oof) if side == "lo" else (yv > oof)).mean())
        return out

    def minutes_quantiles(self, x: pd.DataFrame, mean: np.ndarray, sort: bool = True) -> np.ndarray:
        """rows x MINUTES_QCOLS from binned features x and the mean-minutes prediction. sort=False keeps the
        quantile models' raw order (to measure crossing)."""
        if "minutes_resid" in self.models:
            r = self.models["minutes_resid"]
            q = mean[:, None] + r["table"][np.searchsorted(r["edges"], mean, side="right")]
        else:
            q = np.column_stack([self.models[k].predict(x) for k in MINUTES_QCOLS])
            if "minutes_cqr" in self.models:
                c = self.models["minutes_cqr"]
                q[:, 0] -= c["lo"]
                q[:, 2] += c["hi"]
        if sort:
            q = np.sort(q, axis=1)
        return np.clip(q, MIN_PLAYED, MAX_MINUTES)

    def predict(self, df: pd.DataFrame, calibrated: bool = True) -> pd.DataFrame:
        """p_play, minutes and the per-game line given he plays, one row per input row (same index).
        calibrated=False gives the classifier's own P(plays) even when a calibration was fit."""
        out = pd.DataFrame(index=df.index)
        x = self.binner.transform(df[self.features])
        p = self.models["p_play"].predict_proba(x[self.p_play_features])[:, 1]
        if calibrated and "p_play_cal" in self.models:
            p = np.clip(self.models["p_play_cal"].predict(p), P_CLIP, 1 - P_CLIP)
        out["p_play"] = p
        if "p_play_fallback" in self.models:      # biased first rows (a debut, a trade): v0's "streak" P(plays)
            fb = E.biased_first_rows(df).to_numpy()
            if fb.any():
                f = self.models["p_play_fallback"]
                v0 = B.V0(p_play_method="streak", base_rate=f["base_rate"], lookups={"streak": f["lookup"]})
                out.loc[fb, "p_play"] = v0.p_play(B.streak_inputs(df[fb])).to_numpy()
        out["minutes"] = np.clip(self.models["minutes"].predict(x), 0.0, MAX_MINUTES)
        for s in F.RATE_STATS:
            out[s] = out["minutes"] * self.models[s].predict(x)
        for mk, (att, *_) in MAKES.items():
            out[mk] = out[att] * self.make_pct_pred(df, mk)
        if self.minutes_dist == "none":
            return out[OUTPUTS]
        out[MINUTES_QCOLS] = self.minutes_quantiles(x, out["minutes"].to_numpy(float))
        return out[OUTPUTS + MINUTES_QCOLS]

    def params(self) -> dict:
        return {"model": "composite-hgb", "n_features": len(self.features),
                "n_features_p_play": len(self.p_play_features), "seed": self.seed,
                "hgb": str(self.hgb or "defaults"),
                "p_play_calibration": self.calibration if self.calibration == "none"
                else f"{self.calibration} (leave-one-season-out, clip {P_CLIP:g})",
                "p_play_fallback": self._fallback_param(),
                "minutes_loss": "squared_error", "rate_loss": "poisson",
                "minutes_dist": {"residual": f"residual (leave-one-season-out, {RESID_BINS} bins)",
                                 "quantile_cqr": "quantile_cqr (leave-one-season-out, one offset per tail)"
                                 }.get(self.minutes_dist, self.minutes_dist),
                "makes": ", ".join(f"{mk}: attempts x {'shrunk pct (feature table)' if m == 'shrunk' else
                                   'beta-binomial posterior mean (EB prior by position, drift)'}"
                                   for mk, m in self.make_methods().items()),
                "prebinned": f"quantiles, {MAX_BINS} bins", **self.stopping_params()}

    def _fallback_param(self) -> str:
        """The P(plays) fallback as logged. A model pickled before the option existed (v1, v2) has no instance value
        (the class default would claim "v0_streak"): it reports what it does, none."""
        if "p_play_fallback" in self.models:
            return "v0's streak lookup (fit on the same rows) on biased stint first rows (evaluate.biased_first_rows)"
        setting = self.__dict__.get("p_play_fallback")
        return "none" if setting in (None, "none") or self.models else f"{setting} (after fit)"

    def stopping_params(self) -> dict:
        """The early-stopping setting as logged, and (after fit) the iterations each HGB fit used."""
        hp = {k: self.hgb.get(k, _hgb_default(k)) for k in ("max_iter", "n_iter_no_change", "tol", "scoring")}
        vf = self.hgb.get("validation_fraction", _hgb_default("validation_fraction"))
        out = {"early_stopping": {
                   "grouped": f"on: validation = {ES_SHARE:g} of the training players' rows ({ES_GROUP}, drawn with "
                              f"seed {self.seed}), left out of every HGB fit (binning and make% prior still see them)",
                   "auto": f"sklearn auto: on above 10k rows, validation = random {vf:g} of rows",
                   "refit": f"refit: n_iter from early stopping on {ES_SHARE:g} of the training players' rows "
                            f"({ES_GROUP}, drawn with seed {self.seed}), then every row refit with early stopping off "
                            f"at max_iter = ceil({self.refit_mult:g} x n_iter); OOF folds the same within their rows",
                   "off": "off: every model runs max_iter"}[self.stopping],
               "es_validation_group": {"grouped": ES_GROUP, "refit": ES_GROUP, "auto": "row (random)",
                                       "off": "none"}[self.stopping],
               **{f"es_{k}": v for k, v in hp.items()}}
        if self.stopping == "refit":
            out["refit_mult"] = self.refit_mult
        if self.val_players is not None:
            out["es_val_players"] = len(self.val_players)
            out["es_val_players_sha"] = val_players_sha(self.val_players)
        for kind in ("n_iter", "n_iter_stopped", "best_iter"):
            got = {k[len(kind) + 1:]: v for k, v in self.fit_info.items() if k.startswith(f"{kind}.")}
            if got:
                out[kind] = ", ".join(f"{k} {v}" for k, v in got.items())
        kind = "n_iter_stopped" if self.stopping == "refit" else "n_iter"    # did the stopping fit hit the cap?
        n_iter = {k[len(kind) + 1:]: v for k, v in self.fit_info.items() if k.startswith(f"{kind}.")}
        if n_iter:
            out["n_iter_at_max"] = ",".join(k for k, v in n_iter.items() if v >= hp["max_iter"]) or "none"
        return out


# ---------------------------------------------------------------------------------------------- ablation

def load(path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    return df[df["split"] != "live"].reset_index(drop=True)


def fit_arm(df: pd.DataFrame, drop_groups=(), hgb: dict | None = None, **opts) -> tuple[Composite, pd.DataFrame]:
    """Fit on the training seasons; return the model and the validation rows scored. opts go to Composite."""
    model = Composite(feature_list(drop_groups), hgb=dict(hgb or {}), **opts).fit(df[df["split"] == "train"])
    valid = df[df["split"] == "valid"]
    return model, valid.join(model.predict(valid).add_prefix("pred_"))


def reuse_arm(model: Composite, df: pd.DataFrame, **opts) -> tuple[Composite, pd.DataFrame]:
    """A copy of a fitted model with other PREDICT_ONLY options (no refit); the validation rows scored."""
    import copy

    bad = set(opts) - set(PREDICT_ONLY)
    if bad:
        raise ValueError(f"{sorted(bad)} change the fit; only {PREDICT_ONLY} can be reused")
    m = copy.copy(model)
    for k in PREDICT_ONLY:
        setattr(m, k, opts.get(k, Composite.__dataclass_fields__[k].default))
    valid = df[df["split"] == "valid"]
    return m, valid.join(m.predict(valid).add_prefix("pred_"))


def v0_bar_scored(df: pd.DataFrame, split: str = "valid") -> pd.DataFrame:
    """The v0 bar (fbb.ml.baseline.build_bar, as logged by fbb.ml.baseline), the split's rows scored. The bar is
    fit on the training rows and picked on valid whatever the split (df must hold both)."""
    from fbb.ml import baseline as B

    x = B.inputs(df, F.load_player_seasons())
    *_, bar = B.build_bar(df, x, splits=tuple(dict.fromkeys(("valid", split))), boot=0)
    rows = df["split"] == split
    return B.scored(df[rows], bar.predict(x[rows]))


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
        row.update({k: h.get(k, np.nan) for k in ("pplay_logloss", "mae_minutes", "pinball_minutes",
                                                   "cover_minutes_80", "wse_fg_pct", "wse_ft_pct", "dev_fgm",
                                                   "dev_ftm")})
        if "pinball_minutes" in h.index:
            pr = cmp[(cmp["slice"] == "headline") & (cmp["metric"] == "pinball_minutes")].iloc[0]
            row.update(pinball_lo=pr["lo"], pinball_hi=pr["hi"])
        rows.append(row)
    return pd.DataFrame(rows)


def headline_value(report: dict, metric: str) -> float:
    t = report["table"]
    return float(t[(t["slice"] == "headline") & (t["metric"] == metric)]["mean"].iloc[0])


def coverage_ok(report: dict) -> bool:
    cover = headline_value(report, "cover_minutes_80")
    tails = [headline_value(report, m) for m in ("below_minutes_p10", "above_minutes_p90")]
    return COVER_OK[0] <= cover <= COVER_OK[1] and all(TAIL_OK[0] <= t <= TAIL_OK[1] for t in tails)


def _beats_residual(out: dict, arm: str) -> bool:
    """arm's headline pinball_minutes is below residual's, 95% CI upper bound below 0."""
    name = next(n for n, k in out["keys"].items() if k == f"minutes_{arm}")
    r = out["results"][name]
    pin = r[(r["slice"] == "headline") & (r["metric"] == "pinball_minutes")].iloc[0]
    return bool(pin["diff"] < 0 and pin["hi"] < 0)


def decide_minutes(out: dict) -> str:
    """The minutes study's rule (set 2026-12-18 before any run; quantile_cqr added before the first run, after
    ml-review): "quantile" if it beats residual on pinball and passes the coverage check; else "quantile_cqr" on the
    same test; else "residual" if it passes the coverage check; else "neither". Raises if the arms' lines differ
    (score must be 0: only the minutes outputs may change)."""
    for r in out["results"].values():
        if abs(score_row(r)["diff"]) > 1e-12:
            raise ValueError("the minutes arms differ outside the minutes distribution (score != 0)")
    for arm in ("quantile", "quantile_cqr"):
        if _beats_residual(out, arm) and coverage_ok(out["reports"][arm]):
            return arm
    if coverage_ok(out["reports"]["residual"]):
        return "residual"
    return "neither"


def decide_makes(out: dict) -> dict[str, str]:
    """The makes study's rule (set 2026-12-18 before any run), per stat: "betabin" iff wse_<pct> diff (betabin -
    shrunk) < 0 with the 95% CI upper bound < 0, and the dev_<makes> and ev_dev_<makes> diffs are < 0; else "shrunk".
    Raises if any other headline metric differs between the arms (only make% may change)."""
    name = next(n for n, k in out["keys"].items() if k == MAKES_KEY)
    r = out["results"][name]
    h = r[r["slice"] == "headline"].set_index("metric")
    other = h.drop(index=[m for m in h.index if m in MAKE_METRICS or m == "score"])
    if not len(other) or other["diff"].abs().max() > 1e-12:
        raise ValueError("the makes arms differ outside make% (a non-makes headline metric moved)")
    decision = {}
    for mk, pct in MAKE_STATS.items():
        wse, dev, ev = (h.loc[m] for m in (f"wse_{pct}", f"dev_{mk}", f"ev_dev_{mk}"))
        win = wse["diff"] < 0 and wse["hi"] < 0 and dev["diff"] < 0 and ev["diff"] < 0
        decision[mk] = "betabin" if win else "shrunk"
    return decision


MAKE_VOLUME = {"fgm": (50, 200), "ftm": (20, 100)}   # makes diagnostics: season-to-date attempt bands


def makes_diagnostics(out: dict, frames: dict, reference: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Make% on the valid headline played rows with attempts, both methods from one fitted model, per slice: season-
    to-date attempts before the game (MAKE_VOLUME bands), with / without last season, position. Point estimates:
    rows, share of attempts, attempt-weighted squared error per method and the difference, mean predicted and actual
    make%. Second table, per stat: the prior fit (strengths, means by position, log likelihood vs one pooled mean),
    the median prior strength k_i on the valid rows with / without last season, and the share of rows where the
    feature table's shrunk % is rebuilt exactly from the MAKE_HISTORY columns (checks they line up as of the game)."""
    model = next(iter(out["fitted"].values()))
    df = frames[reference]
    v = df[(df["split"] == "valid") & (df["played"] == 1)]
    v = v[E.headline_rows(v)]
    rows, prior_rows = [], []
    for mk, (att, pct, league) in MAKES.items():
        h = MAKE_HISTORY[mk]
        w = v[v[att] > 0]
        a = w[att].to_numpy(float)
        y = w[mk].to_numpy(float) / a
        pred = {m: model.make_pct_pred(w, mk, m) for m in MAKE_PCTS}
        lo, hi = MAKE_VOLUME[mk]
        sa, pa = w[h["szn_a"]], w[h["prev_a"]].fillna(0)
        sl = {"headline": np.ones(len(w), bool), "szn_att_0": sa == 0, f"szn_att_1-{lo - 1}": sa.between(1, lo - 1),
              f"szn_att_{lo}-{hi - 1}": sa.between(lo, hi - 1), f"szn_att_{hi}plus": sa >= hi,
              "no_last_season": pa == 0, "last_season": pa > 0}
        grp = _prior_group(w["position"])
        sl.update({f"position_{g}": grp == g for g in sorted(set(grp.tolist()))})
        for name, m in sl.items():
            m = np.asarray(m, bool)
            if not m.any():
                continue
            r = {"stat": mk, "slice": name, "rows": int(m.sum()), "att_share": float(a[m].sum() / a.sum()),
                 "actual_pct": float((y[m] * a[m]).sum() / a[m].sum())}
            for meth, p in pred.items():
                r[f"wse_{meth}"] = float((a[m] * (p[m] - y[m]) ** 2).sum() / a[m].sum())
                r[f"pred_pct_{meth}"] = float((p[m] * a[m]).sum() / a[m].sum())
            r["wse_diff"] = r["wse_betabin"] - r["wse_shrunk"]
            rows.append(r)
        pr = model.models["make_prior"][mk]
        _, k = _prior_mean_strength(pr, _prior_group(v["position"]), v[h["prev_m"]], v[h["prev_a"]])
        has_prev = v[h["prev_a"]].fillna(0).to_numpy() > 0
        prior0 = ((v[h["prev_m"]] + F.LEAGUE_PRIOR_ATTEMPTS * league) / (v[h["prev_a"]] + F.LEAGUE_PRIOR_ATTEMPTS)
                  ).fillna(league)
        kf = F.FG_PRIOR_ATTEMPTS if mk == "fgm" else F.FT_PRIOR_ATTEMPTS
        rebuilt = (v[h["szn_m"]] + kf * prior0) / (v[h["szn_a"]] + kf)
        prior_rows.append({"stat": mk, "kappa0": pr["kappa0"], "kappa1": pr["kappa1"], "shrunk_k": kf,
                           **{f"mu_pos{g}": m for g, m in pr["mu"].items()}, "mu_pooled": pr["mu_pooled"],
                           "loglik": pr["loglik"], "loglik_pooled": pr["loglik_pooled"], "n_player_seasons": pr["n"],
                           "converged": pr["converged"], "converged_pooled": pr["converged_pooled"],
                           "valid_k_median_last_season": float(np.median(k[has_prev])) if has_prev.any() else np.nan,
                           "valid_k_no_last_season": float(np.median(k[~has_prev])) if (~has_prev).any() else np.nan,
                           "valid_share_no_last_season": float((~has_prev).mean()),
                           "shrunk_rebuilt_share": float((rebuilt - v[pct]).abs().lt(1e-9).mean())})
    return pd.DataFrame(rows), pd.DataFrame(prior_rows)


_STUDY_DEFAULT = object()


def loso_folds(seasons) -> dict[int, tuple[int, ...]]:
    """The makes_loso folds over the seasons present: each training season held out in turn (prior fit on the other
    training seasons), and the validation season (fit on every training season, as the makes study)."""
    seasons = sorted(int(s) for s in seasons)
    train = [s for s in seasons if F.SPLITS.get(s) == "train"]
    folds = {s: tuple(t for t in train if t != s) for s in train if len(train) > 1}
    folds.update({s: tuple(train) for s in seasons if F.SPLITS.get(s) == "valid"})
    return folds


def makes_loso(df: pd.DataFrame, folds: dict | None = None, boot: int = E.BOOT) -> pd.DataFrame:
    """Leave-one-season-out make% check, no HGB (the makes study only scores 2025). Per fold (held-out season ->
    seasons the make prior is fit on; default loso_folds) and stat: the prior from the fit seasons' player-season
    totals (fit_make_prior, as Composite.fit), then betabin vs shrunk attempt-weighted squared error of the make%
    on the held-out season's headline played rows with attempts (evaluate's wse_<pct>), the difference (betabin -
    shrunk, negative = betabin better) and its 95% CI from the date x player bootstrap over those rows. df needs the
    MAKE_HISTORY columns. Caveat: a held-out middle season's totals still enter the fit as the next season's
    last-season inputs (its makes are covariates there, never targets)."""
    folds = loso_folds(df["season"].unique()) if folds is None else folds
    rows = []
    for held, fit_on in folds.items():
        v = df[(df["season"] == held) & (df["played"] == 1)]
        v = v[E.headline_rows(v)].reset_index(drop=True)
        rs = E.resamples(v, boot=boot)
        for mk, (att, pct, league) in MAKES.items():
            t = player_season_totals(df[df["season"].isin(fit_on)], mk)
            pr = fit_make_prior(t["made"], t["att"], t["prev_m"], t["prev_a"], t["group"])
            h = MAKE_HISTORY[mk]
            a = v[att].to_numpy(float)
            has = a > 0
            y = v[mk].to_numpy(float) / np.where(has, a, 1.0)
            bb = betabin_pct(pr, _prior_group(v["position"]), v[h["szn_m"]], v[h["szn_a"]], v[h["prev_m"]],
                             v[h["prev_a"]])
            sh = v[pct].fillna(league).clip(0.0, 1.0).to_numpy(float)
            every = np.ones(len(v), bool)
            se_b, se_s = np.where(has, bb - y, 0.0) ** 2, np.where(has, sh - y, 0.0) ** 2
            means, counts, reps = E._boot([(se_b, has, a, every), (se_s, has, a, every), (se_b - se_s, has, a, every)],
                                          rs)
            lo, hi = E._interval(reps)
            lo, hi = (lo[2], hi[2]) if len(lo) else (np.nan, np.nan)
            rows.append({"held_out": held, "fit_on": ",".join(map(str, fit_on)), "stat": mk, "pct": MAKE_STATS[mk],
                         "rows": int(counts[0]), "kappa0": pr["kappa0"], "kappa1": pr["kappa1"],
                         "converged": pr["converged"], "wse_shrunk": means[1], "wse_betabin": means[0],
                         "wse_diff": means[2], "lo": lo, "hi": hi, "rel_diff": means[2] / means[1]})
    return pd.DataFrame(rows)


def run_makes_loso(features_dir=F.OUT_DIR, boot: int = E.BOOT, save_dir=_STUDY_DEFAULT) -> pd.DataFrame:
    """makes_loso on the current build (the makes study's reference), printed and saved as loso-<time>.csv in the
    makes study's folder (save_dir=None: don't save)."""
    st = STUDIES["makes"]
    save_dir = st["save_dir"] if save_dir is _STUDY_DEFAULT else save_dir
    df = require_make_history(load(features_dir / st["reference"]), "makes --loso")
    out = makes_loso(df, boot=boot)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print("make% leave-one-season-out: betabin - shrunk attempt-weighted squared error on the held-out season's "
              "headline played rows (negative = betabin better), 95% CI from the date x player bootstrap:")
        print(out.round(6).to_string(index=False))
    if save_dir is not None:
        from pathlib import Path

        Path(save_dir).mkdir(parents=True, exist_ok=True)
        path = Path(save_dir) / f"loso-{pd.Timestamp.now().strftime('%Y%m%d-%H%M%S')}.csv"
        out.to_csv(path, index=False)
        print("Saved:", path)
    return out


DIAG_SLICES = ("headline", "min_10_15", "min_15plus", "missed_1-2", "teammates_out")
DIAG_METRICS = ("cover_minutes_80", "below_minutes_p10", "above_minutes_p90", "width_minutes_80", "pinball_minutes")


def minutes_diagnostics(out: dict, frames: dict, arms: dict) -> pd.DataFrame:
    """Per arm with a minutes distribution, on the valid played headline rows: quantile crossing before sorting, the
    share of rows exactly on p10 or p90, fit_info (n_iter_, OOF MAE, CQR offsets); and per slice the coverage
    metrics, with the 95% CI on the headline."""
    rows = []
    for name, model in out["fitted"].items():
        if model.minutes_dist == "none":
            continue
        df = frames[arms[name][0]]
        v = df[(df["split"] == "valid") & (df["played"] == 1)]
        v = v[E.headline_rows(v)]
        x = model.binner.transform(v[model.features])
        mean = np.clip(model.models["minutes"].predict(x), 0.0, MAX_MINUTES)
        q = model.minutes_quantiles(x, mean, sort=False)
        qs = model.minutes_quantiles(x, mean)
        y = v["minutes"].to_numpy(float)
        row = {"arm": name, "crossing": float((np.diff(q, axis=1) < 0).any(axis=1).mean()),
               "endpoint_ties": float(((y == qs[:, 0]) | (y == qs[:, 2])).mean()), **model.fit_info}
        t = out["reports"][name]["table"]
        for sl in DIAG_SLICES:
            for m in DIAG_METRICS:
                hit = t[(t["slice"] == sl) & (t["metric"] == m)]
                row[f"{sl}.{m}"] = float(hit["mean"].iloc[0]) if len(hit) else np.nan
                if sl == "headline" and len(hit):
                    row[f"{sl}.{m}_lo"], row[f"{sl}.{m}_hi"] = float(hit["lo"].iloc[0]), float(hit["hi"].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def with_stopping(arms: dict, stopping: str | None) -> dict:
    """arms with Composite.stopping set in every arm's options (None: unchanged). An arm that sets its own stopping
    to something else raises (the stopping study compares stopping modes, so it takes no override)."""
    if stopping is None:
        return arms
    if stopping not in STOPPINGS:
        raise ValueError(f"stopping must be one of {STOPPINGS}, not {stopping!r}")
    out = {}
    for name, (fname, drop, *opts) in arms.items():
        o = dict(opts[0]) if opts else {}
        if o.get("stopping", stopping) != stopping:
            raise ValueError(f"arm {name!r} sets stopping={o['stopping']!r}; it can't be overridden with {stopping!r}")
        out[name] = (fname, drop, {**o, "stopping": stopping})
    return out


def with_refit_mult(arms: dict, mult: float | None) -> dict:
    """arms with Composite.refit_mult = mult in every arm whose stopping is (or defaults to) "refit"
    (None: unchanged)."""
    if mult is None:
        return arms
    default = Composite.__dataclass_fields__["stopping"].default
    out = {}
    for name, (fname, drop, *opts) in arms.items():
        o = dict(opts[0]) if opts else {}
        out[name] = (fname, drop, {**o, "refit_mult": mult}) if o.get("stopping", default) == "refit" else \
            (fname, drop, *opts)
    return out


def ablate(features_dir=F.OUT_DIR, boot: int = E.BOOT, log: bool = True, arms=None, comparisons=None,
           save_dir=_STUDY_DEFAULT, study: str = "ablate", stopping: str | None = None,
           refit_mult: float | None = None) -> dict:
    """Fit each arm, compare per the study's comparisons on the validation season, save, log. `study` names the
    STUDIES entry (reference build, arms, comparisons, run name); arms / comparisons / save_dir override it
    (save_dir=None: don't save). stopping sets Composite.stopping in every arm (with_stopping; None = each arm's own,
    default "refit"); "auto" reproduces the runs made through commit 74d95ab. refit_mult sets Composite.refit_mult in
    every "refit" arm (with_refit_mult; None = REFIT_MULT)."""
    import time

    st = STUDIES[study]
    arms = with_refit_mult(with_stopping(st["arms"] if arms is None else arms, stopping), refit_mult)
    comparisons = st["comparisons"] if comparisons is None else comparisons
    save_dir = st["save_dir"] if save_dir is _STUDY_DEFAULT else save_dir
    reference = st["reference"]
    frames = {f: load(features_dir / f) for f in {v[0] for v in arms.values()} | {reference}}
    try:
        frames = {f: require_make_history(d, f"{study}: {f}") for f, d in frames.items()}   # make% inputs (v6+)
    except ValueError as e:
        if study != "ablate":
            raise
        raise ValueError(f"{e}. The ablate study is the v4 record (MLflow 19e70a6b) and no longer re-runs: it needs "
                         f"ARMS / REFERENCE pointed at v{F.FEATURE_VERSION} builds at both rotation cutoffs (the current "
                         "feature_list, make% inputs, head_eligible for the P(plays) fallback), not just a new default "
                         "build; since v7 teammates-out is lagged, so it is no longer an upper bound") from None
    ref = frames[reference]
    ref_valid = ref[ref["split"] == "valid"]
    fitted, scored, reports, shared = {}, {}, {}, {}
    for name, (fname, drop, *opts) in arms.items():
        t = time.time()
        opts = dict(opts[0]) if opts else {}
        fit_key = (fname, tuple(drop), repr(sorted((k, v) for k, v in opts.items() if k not in PREDICT_ONLY)))
        if fit_key in shared:          # differs from an earlier arm only in predict-time options: same fit
            fitted[name], scored[name] = reuse_arm(shared[fit_key], frames[fname],
                                                   **{k: v for k, v in opts.items() if k in PREDICT_ONLY})
        else:
            fitted[name], scored[name] = fit_arm(frames[fname], drop, **opts)
            shared[fit_key] = fitted[name]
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
    if st.get("makes_diag"):
        out["makes_diag"], out["make_prior"] = makes_diagnostics(out, frames, reference)
        with pd.option_context("display.width", 220, "display.max_columns", 30):
            print("\nmake% prior fit (training player-seasons) and checks:")
            print(out["make_prior"].round(4).to_string(index=False))
            print("\nmake% by slice (valid headline played rows with attempts; point estimates):")
            print(out["makes_diag"].round(5).to_string(index=False))
    if any(m.minutes_dist != "none" for m in fitted.values()):
        out["minutes_diag"] = minutes_diagnostics(out, frames, arms)
        with pd.option_context("display.width", 200, "display.max_columns", 30):
            print("\nMinutes distribution diagnostics (valid played headline rows unless the column names a slice):")
            print(out["minutes_diag"].round(4).T.to_string())
    if st.get("decide"):
        out["decision"] = globals()[st["decide"]](out)
        print(f"\nDecision ({st['decide']}, rule set before the run): {out['decision']}")
    if save_dir is not None:
        print("Saved:", save(out, save_dir))
    if log:
        try:
            print("MLflow parent run:", log_ablation(out, arms, features_dir, boot, ref, study))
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
    if "minutes_diag" in out:
        out["minutes_diag"].to_csv(d / "minutes_diagnostics.csv", index=False)
    if "decision" in out:
        (d / "decision.txt").write_text(f"{out['decision']}\n", encoding="utf-8")
    for k in ("makes_diag", "make_prior"):
        if k in out:
            out[k].to_csv(d / f"{k}.csv", index=False)
    return str(d)


def reliability_figure(reports: dict):
    """P(plays) reliability on the valid headline availability rows, one line per arm."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="0.7", lw=1, ls="--", label="perfect")
    for name, rep in reports.items():
        cal = rep["calibration"]
        ax.plot(cal["mean_pred"], cal["share_played"], marker="o", ms=3, lw=1.2,
                label=f"{name} (ECE {rep['ece']:.4f})")
    ax.set(xlabel="mean predicted P(plays)", ylabel="share played", xlim=(0, 1), ylim=(0, 1),
           title="P(plays) reliability, valid headline")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    return fig


def log_ablation(out: dict, arms: dict, features_dir, boot: int, ref: pd.DataFrame, study: str = "ablate") -> str:
    import mlflow

    from fbb.ml import tracking

    st = STUDIES[study]
    cutoff = pd.Timestamp(ref["game_date"].max()).date().isoformat()
    common = {"data_cutoff": cutoff, "feature_version": st["feature_version"]}
    with tracking.start_run("projections", run_name=st["run_name"],
                            tags={"model": st["model_tag"], "decide_on": st["decide_on"]},
                            **common) as parent:
        mlflow.log_params({"boot": boot, "reference": st["reference"], "p_play_min_ewm": E.P_PLAY_MIN_EWM,
                           "p_play_pop": E.P_PLAY_POP,
                           "comparisons": "; ".join(out["results"])})
        for name, (fname, drop, *opts) in arms.items():
            model, rep = out["fitted"][name], out["reports"][name]
            with tracking.start_run("projections", run_name=f"ablation: {name}", nested=True,
                                    tags={"model": "composite-hgb", "arm": name,
                                          **({"final_fit_early_stopping": "off"} if model.stopping == "refit"
                                             else {})}, **common):
                mlflow.log_params({**model.params(), "features": fname, "dropped_groups": ",".join(drop) or "none",
                                   "parquet_sha256": F.file_sha256(features_dir / fname), "boot": boot})
                mlflow.log_metrics(E.metrics_dict(rep, "valid"))
                if model.fit_info:
                    mlflow.log_metrics({f"fit.{k}": float(v) for k, v in model.fit_info.items()})
                mlflow.log_text(rep["table"].to_csv(index=False), "eval/valid_slices.csv")
                mlflow.log_text(rep["calibration"].to_csv(index=False), "eval/valid_calibration.csv")
        for name, cmp in out["results"].items():
            r, k = score_row(cmp), out["keys"][name]
            key = f"valid.headline.score_{k}"
            mlflow.log_metrics({key: r["diff"], f"{key}_lo": r["lo"], f"{key}_hi": r["hi"]})
            for m in st.get("diff_metrics", ()):
                hit = cmp[(cmp["slice"] == "headline") & (cmp["metric"] == m)]
                if len(hit):
                    key = f"valid.headline.{m}_diff_{k}"
                    mlflow.log_metrics({key: hit["diff"].iloc[0], f"{key}_lo": hit["lo"].iloc[0],
                                        f"{key}_hi": hit["hi"].iloc[0]})
            pin = cmp[(cmp["slice"] == "headline") & (cmp["metric"] == "pinball_minutes")]
            if len(pin):
                p = pin.iloc[0]
                key = f"valid.headline.pinball_minutes_diff_{k}"
                mlflow.log_metrics({key: p["diff"], f"{key}_lo": p["lo"], f"{key}_hi": p["hi"]})
            mlflow.log_text(cmp.to_csv(index=False), f"compare/{k}.csv")
        mlflow.log_text(out["table"].to_csv(index=False), "compare/summary.csv")
        mlflow.log_figure(reliability_figure(out["reports"]), "eval/valid_reliability.png")
        if "minutes_diag" in out:
            mlflow.log_text(out["minutes_diag"].to_csv(index=False), "eval/minutes_diagnostics.csv")
        if "decision" in out:
            mlflow.set_tag("decision", str(out["decision"]))
        for k in ("makes_diag", "make_prior"):
            if k in out:
                mlflow.log_text(out[k].to_csv(index=False), f"eval/{k}.csv")
    return parent.info.run_id


def main(argv=None):
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    helps = {"ablate": "feature/build comparisons with default HGB settings (v4 builds)",
             "calibrate": "P(plays) raw vs isotonic on the current build",
             "minutes": "minutes distribution: residual vs quantile HGB on the current build",
             "makes": "make%: shrunk vs empirical-Bayes beta-binomial on the current build",
             "stopping": "early stopping: held-out players vs sklearn's random rows on the current build",
             "refit": "final fit: refit at fixed n_iter (no stopping) vs grouped early stopping on the current build"}
    for name, h in helps.items():
        sp = sub.add_parser(name, help=h)
        sp.add_argument("--no-log", action="store_true", help="don't log to MLflow")
        sp.add_argument("--boot", type=int, default=E.BOOT, help="bootstrap resamples (dates x players)")
        sp.add_argument("--features-dir", type=Path, default=F.OUT_DIR)
        if name not in ("stopping", "refit"):
            sp.add_argument("--stopping", choices=STOPPINGS, default=None,
                            help="early stopping of every HGB fit (default: refit); auto reproduces the runs made "
                                 "through commit 74d95ab")
        sp.add_argument("--refit-mult", type=float, default=None,
                        help="refit arms: final max_iter = ceil(this x the early-stopped n_iter) "
                             f"(default {REFIT_MULT})")
    sub.choices["makes"].add_argument("--loso", action="store_true",
                                      help="only the leave-one-season-out make%% check (no HGB, not logged)")
    sp = sub.add_parser("register", help="fit the composite on the training seasons, log it and register it as "
                                         "fbb-projection (no alias)")
    sp.add_argument("--boot", type=int, default=E.BOOT, help="bootstrap resamples (dates x players)")
    sp.add_argument("--features-dir", type=Path, default=F.OUT_DIR)
    sp.add_argument("--no-register", action="store_true", help="log the run and the model, no registry version")
    sp = sub.add_parser("final-test", help="the pre-registered deviance gate: registered fbb-projection VERSION vs "
                                           "the v0 bar on the test season, once (clean tree, model logged from HEAD)")
    sp.add_argument("--version", type=int, required=True, help="fbb-projection version (the finalist)")
    sp.add_argument("--features-dir", type=Path, default=F.OUT_DIR)
    a = p.parse_args(argv)
    if a.cmd == "final-test":
        from fbb.ml import pyfunc

        pyfunc.final_test(a.version, a.features_dir)
        return
    if a.cmd == "register":
        from fbb.ml import pyfunc

        pyfunc.register(a.features_dir, boot=a.boot, do_register=not a.no_register)
        return
    if getattr(a, "loso", False):
        run_makes_loso(a.features_dir, boot=a.boot)
        return
    ablate(a.features_dir, boot=a.boot, log=not a.no_log, study=a.cmd, stopping=getattr(a, "stopping", None),
           refit_mult=a.refit_mult)


if __name__ == "__main__":
    main()
