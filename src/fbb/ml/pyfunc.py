"""MLflow pyfunc wrappers for the projection models. Kept apart so fbb.ml.baseline imports without mlflow.

    python -m fbb.ml.models register              # fit the composite on the training seasons, log, register
    python -m fbb.ml.models register --no-register  # log the run and the model, don't create a registry version

`fbb-projection` (CompositePyFunc) serves fbb.ml.models.Composite: input = feature-table rows, output per row =
p_play, the mean line given he plays (minutes and every count stat, fgm / ftm included) and minutes_p10 / _p50 / _p90.

Serving contract: run features.build on full seasons (every game from opening night on, last season included),
then take the dates to score. A build on a date-filtered slice of the box scores looks fine but is wrong: every
season-to-date column restarts at the slice (the make% inputs mk_szn_* go to 0, so the beta-binomial make% falls
back to the prior; minutes and rates lose their history). check_serving_input runs before every prediction and
raises on such input (rules in its docstring); it never repairs a frame.
"""
from __future__ import annotations

from importlib.metadata import version

import mlflow.pyfunc
import numpy as np
import pandas as pd

from fbb.ml import features as F
from fbb.ml.baseline import V0, V0Bar

MODEL_NAME = "fbb-projection"
META_IN = ["season", "game_date"]       # the meta columns the guard reads
SERVING_RATE = 0.45     # team games per day since opening night, lower bound (82 games in ~174 days = 0.47) ...
SERVING_SLACK = 5.0     # ... minus this many games. Full builds 2022-27: the bound holds on every row by >= 1.9 games
LATEST_OPENER = (10, 31)   # season without a recorded opener: count days from Oct 31 (openers 2022-27: Oct 18-24)
SZN_TOL = 0.5           # mk_szn_fga / fta vs the season rates x minutes: full builds agree to 1e-12 attempts
PREV_ZERO_MIN = {"fga": 100.0, "fta": 500.0}   # last season's minutes (file) above which 0 attempts is impossible
                                               # (full builds 2022-27: 0 FGA at most 5 min, 0 FTA at most 172 min)


def pip_requirements(extra=()) -> list[str]:
    """What loading a model needs, pinned to this environment (MLflow's inference is slow and over-broad).
    The fbb package itself is not on PyPI: load models from a checkout of this repo, at the run's git_sha tag."""
    return [f"{p}=={version(p)}" for p in ("mlflow", "pandas", "numpy", "pyarrow", *extra)]


class V0PyFunc(mlflow.pyfunc.PythonModel):
    """v0 (or the V0Bar) as a pyfunc: input = fbb.ml.baseline.inputs() rows, output = p_play and the line."""

    def __init__(self, v0: V0 | V0Bar):
        self.v0 = v0

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        return self.v0.predict(model_input)


# ---------------------------------------------------------------------------------------------- serving guard

def serving_columns(features) -> list[str]:
    from fbb.ml.models import MAKE_HISTORY_COLS

    return META_IN + list(features) + MAKE_HISTORY_COLS


def season_openers(df: pd.DataFrame) -> dict[int, str]:
    """First game date per season of a full build (ISO dates): the guard's day 0 for those seasons."""
    got = pd.to_datetime(df["game_date"]).groupby(df["season"].astype(int)).min()
    return {int(s): d.date().isoformat() for s, d in got.items()}


def _fail(df: pd.DataFrame, bad, what: str):
    bad = np.asarray(bad, bool)
    if bad.any():
        r = df[bad].iloc[0]
        who = f"player {r['nba_player_id']}, " if "nba_player_id" in df else ""
        raise ValueError(f"serving guard: {int(bad.sum())} of {len(df)} rows {what} (first: {who}season "
                         f"{int(r['season'])}, {pd.Timestamp(r['game_date']).date()}). Build features on full "
                         "seasons (features.build on every game since last season's opener), then take the dates")


def check_serving_input(df: pd.DataFrame, features, openers: dict | None = None) -> pd.DataFrame:
    """df unchanged if it looks like rows of a full-season features.build, else ValueError. The rules:
    1. Columns: every tree feature and make% input (MAKE_HISTORY_COLS) present, plus season and game_date; no
       catalog feature (features.FEATURE_COLUMNS) the model wasn't fit on (a feature table of another version).
       That last check fires only on direct calls: a loaded model's signature enforcement drops extra columns
       first, so a scorer must compare the model's feature_version tag with features.FEATURE_VERSION itself.
       mk_szn_* must be filled (season-to-date sums are never blank in a build).
    2. Make% inputs agree with the tree features of the same row (features.build computes both from the same box
       scores, so a real build matches to rounding): no games played this season -> mk_szn_* all 0; otherwise
       mk_szn_fga / _fta = fga / fta_p36_szn x min_szn x games_played_szn / 36 within SZN_TOL attempts. mk_prev_*
       filled wherever prior_gp is (mk_prev_* also read the box scores when the player-season file lacks a row, so
       not the reverse), and mk_prev_fga / _fta > 0 when last season's minutes (prior_min x prior_gp, from the
       file) reach PREV_ZERO_MIN. Not a tolerance on the totals: prior_* come from the file only, mk_prev_* from the
       box scores first, and a stale file must not block serving. Makes never exceed attempts. This catches make inputs that were dropped, zero-filled
       (betabin_pct nan_to_num's blanks to 0) or joined from another build.
    3. Calendar (the date-filtered build, which passes 2 because both sides restart at the slice): each row's
       team_game_no - 1 (team games before it) >= SERVING_RATE x days since the season's opener - SERVING_SLACK.
       Openers come from `openers` (season -> date, recorded from the training build), else Oct 31 of the year
       before the season, later than every opener on record, so the bound only loosens. A slice that starts d days
       after the opener trips its first rows once 0.45 d > 5 (d >= 12) and trips every row while it misses about
       11 + 0.04 x (days into the season) days; a slice closer to opening night than that is not caught. Checked on
       real builds, one date at a time: 2025 slices from Nov 15 / Dec 1 / Jan 15 / Mar 1 and 2027 slices from
       Nov 3 / 15 / Dec 1 tripped every date; 2025 from Nov 3 (12 days in) 87% of dates; one week in, ~0-17%.
       A season that opens after Oct 31 without a recorded opener (a lockout) would trip it."""
    from fbb.ml.models import MAKE_HISTORY, MAKE_HISTORY_COLS

    need = serving_columns(features)
    missing = [c for c in need if c not in df]
    if missing:
        raise ValueError(f"serving guard: missing columns {missing}: pass rows of a features v{F.FEATURE_VERSION} "
                         "build (python -m fbb.ml.features), full seasons, then subset dates")
    extra = [c for c in F.FEATURE_COLUMNS if c in df and c not in set(features)]
    if extra:
        raise ValueError(f"serving guard: feature columns {extra} are not in this model: the feature table is from "
                         "another feature version than the model's (see its feature_version tag)")
    num = df[MAKE_HISTORY_COLS + ["games_played_szn", "min_szn", "team_game_no"]].apply(pd.to_numeric)
    szn = [h["szn_m"] for h in MAKE_HISTORY.values()] + [h["szn_a"] for h in MAKE_HISTORY.values()]
    _fail(df, num[szn].isna().any(axis=1), "have blank season-to-date make inputs (mk_szn_*)")
    _fail(df, (num[MAKE_HISTORY_COLS] < 0).any(axis=1), "have negative make inputs")
    for h in MAKE_HISTORY.values():
        _fail(df, (num[h["szn_m"]] > num[h["szn_a"]]) | (num[h["prev_m"]] > num[h["prev_a"]]),
              f"have more makes than attempts ({h['szn_m']} / {h['prev_m']})")
    gp = num["games_played_szn"].fillna(0)
    _fail(df, (gp <= 0) & (num[szn] != 0).any(axis=1), "have season-to-date makes or attempts before any game played")
    minutes = num["min_szn"] * gp
    prior_min = pd.to_numeric(df["prior_min"]) * pd.to_numeric(df["prior_gp"])
    for att in ("fga", "fta"):
        h = next(v for v in MAKE_HISTORY.values() if v["szn_a"] == f"mk_szn_{att}")
        est = pd.to_numeric(df[f"{att}_p36_szn"]) * minutes / 36
        _fail(df, (gp > 0) & est.notna() & ((est - num[h["szn_a"]]).abs() > SZN_TOL),
              f"have season-to-date attempts ({h['szn_a']}) that disagree with {att}_p36_szn x min_szn x "
              "games_played_szn (make inputs zero-filled or from another build?)")
        prev = num[h["prev_a"]]
        _fail(df, prev.isna() & pd.to_numeric(df["prior_gp"]).notna(), f"have {h['prev_a']} blank where prior_gp is filled")
        _fail(df, (prior_min >= PREV_ZERO_MIN[att]) & (prev <= 0),
              f"have no last-season attempts ({h['prev_a']} = 0) after {PREV_ZERO_MIN[att]:g}+ minutes last season "
              "(make inputs zero-filled?)")
    season = pd.to_numeric(df["season"]).astype(int)
    fallback = pd.to_datetime((season - 1).astype(str) + f"-{LATEST_OPENER[0]:02d}-{LATEST_OPENER[1]:02d}")
    known = pd.to_datetime(season.map({int(k): v for k, v in (openers or {}).items()}))
    day0 = known.where(known.notna(), fallback)
    days = (pd.to_datetime(df["game_date"]) - day0).dt.days.clip(lower=0)
    _fail(df, num["team_game_no"].isna(), "have no team_game_no")
    _fail(df, pd.to_datetime(df["game_date"]).isna(), "have no game_date")
    _fail(df, num["team_game_no"] - 1 < SERVING_RATE * days - SERVING_SLACK,
          f"have fewer team games before them than {SERVING_RATE:g} per day since opening night - "
          f"{SERVING_SLACK:g} (a build on a date-filtered slice?)")
    return df


class CompositePyFunc(mlflow.pyfunc.PythonModel):
    """fbb.ml.models.Composite as a pyfunc (registered as fbb-projection). Input = rows of a full-season
    features.build (module docstring: build full seasons, then subset dates); check_serving_input raises on
    anything else. Output = Composite.predict(calibrated=True), same index: p_play, minutes, the count stats and
    minutes_p10 / _p50 / _p90. `openers` (season -> first game date) anchors the guard's calendar rule."""

    def __init__(self, model, openers: dict | None = None):
        self.model = model
        self.openers = dict(openers or {})

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        check_serving_input(model_input, self.model.features, self.openers)
        return self.model.predict(model_input, calibrated=True)


def serving_frame(df: pd.DataFrame, features) -> pd.DataFrame:
    """The serving columns with features.build's own dtypes (MLflow won't cast int64 to float64, so a signature
    of floats would reject a build's integer columns; a build never leaves those blank)."""
    x = df[serving_columns(features)].copy()
    x["game_date"] = pd.to_datetime(x["game_date"])
    return x


def signature(model, frame: pd.DataFrame):
    """Model signature from a training frame (all rows, so columns with blanks anywhere are marked optional; the
    guard still refuses a frame without them)."""
    from mlflow.models import infer_signature

    x = serving_frame(frame, model.features)
    return infer_signature(x, model.predict(x.head(200), calibrated=True))


# ---------------------------------------------------------------------------------------------- fit, log, register

def features_run_id(sha: str) -> str:
    """The `features` experiment run that logged the Parquet file with this sha256 (latest finished), or 'none'."""
    import mlflow

    try:
        runs = mlflow.search_runs(experiment_names=["features"], output_format="list",
                                  filter_string=f"params.parquet_sha256 = '{sha}' and attributes.status = 'FINISHED'",
                                  order_by=["attributes.start_time DESC"], max_results=1)
    except Exception:
        return "none"
    return runs[0].info.run_id if runs else "none"


def register(features_dir=F.OUT_DIR, boot: int | None = None, do_register: bool = True, fit=None) -> dict:
    """Fit Composite (current defaults) on the training seasons of the current build, score the validation season
    against the v0 bar, log one run in experiment `projections` with the model (signature, input example) and
    register it as MODEL_NAME (no alias: the Phase 4 backtest gate moves @champion). Test-season labels are not read (its dates and features feed only the guard and the openers).
    `fit` (frame -> fitted Composite) is for tests. Returns run_id, version and the validation numbers."""
    import mlflow

    from fbb.ml import evaluate as E
    from fbb.ml import models as M
    from fbb.ml import tracking

    boot = E.BOOT if boot is None else boot
    path = features_dir / M.CURRENT
    full = M.require_make_history(pd.read_parquet(path), "register")
    check_serving_input(full, M.feature_list())          # a full build must pass the guard, every season
    openers = season_openers(full)
    df = full[full["split"].isin(["train", "valid"])].reset_index(drop=True)
    train, valid = df[df["split"] == "train"], df[df["split"] == "valid"]
    seasons = sorted(int(s) for s in train["season"].unique())
    model = (fit or (lambda d: M.Composite(M.feature_list()).fit(d)))(train)
    scored = valid.join(model.predict(valid).add_prefix("pred_"))
    report = E.evaluate(scored, boot=boot)
    cmp = E.compare(M.v0_bar_scored(df), scored, ref=valid, boot=boot, allow_unmatched_headline=False)
    score = M.score_row(cmp)
    sha = F.file_sha256(path)
    cutoff = pd.Timestamp(train["game_date"].max()).date().isoformat()
    tags = {"model": "composite-hgb", "training_seasons": ",".join(map(str, seasons)),
            "out_of_sample_seasons": "2025 (valid), 2026 (test, not read here)",
            "serving_contract": "features.build on full seasons, then subset dates (check_serving_input raises)",
            **({"final_fit_early_stopping": "off"} if model.stopping == "refit" else {})}
    with tracking.start_run("projections", run_name=f"{MODEL_NAME} composite (train {seasons[0]}-{seasons[-1]})",
                            data_cutoff=cutoff, feature_version=F.FEATURE_VERSION, tags=tags) as run:
        mlflow.log_params({**model.params(), "features": path.name, "parquet_sha256": sha,
                           "features_run_id": features_run_id(sha), "training_seasons": ",".join(map(str, seasons)),
                           "training_rows": len(train), "boot": boot, "p_play_min_ewm": E.P_PLAY_MIN_EWM,
                           "p_play_pop": E.P_PLAY_POP, "serving_rate": SERVING_RATE, "serving_slack": SERVING_SLACK,
                           "season_openers": str(openers)})
        mlflow.log_metrics(E.metrics_dict(report, "valid"))
        mlflow.log_metrics({"valid.headline.score_vs_v0_bar": score["diff"],
                            "valid.headline.score_vs_v0_bar_lo": score["lo"],
                            "valid.headline.score_vs_v0_bar_hi": score["hi"]})
        mlflow.log_metrics({f"fit.{k}": float(v) for k, v in model.fit_info.items()})
        mlflow.log_text(report["table"].to_csv(index=False), "eval/valid_slices.csv")
        mlflow.log_text(report["calibration"].to_csv(index=False), "eval/valid_calibration.csv")
        mlflow.log_figure(E.reliability_figure(report["calibration"], "composite P(plays), valid"),
                          "eval/valid_reliability.png")
        mlflow.log_text(cmp.to_csv(index=False), "compare/vs_v0_bar.csv")
        example = serving_frame(train, model.features).dropna(subset=["min_szn", "prior_gp"]).head(3)
        info = mlflow.pyfunc.log_model(name="model", python_model=CompositePyFunc(model, openers),
                                       signature=signature(model, train), input_example=example,
                                       pip_requirements=pip_requirements(("scikit-learn", "scipy")),
                                       registered_model_name=MODEL_NAME if do_register else None)
    out = {"run_id": run.info.run_id, "version": getattr(info, "registered_model_version", None),
           "training_seasons": seasons, "score_vs_v0_bar": score, "report": report, "model": model}
    print(f"MLflow run {out['run_id']} (experiment projections); {MODEL_NAME} version {out['version']} "
          f"(no alias set); training seasons {seasons}")
    print(f"valid 2025 vs v0 bar: score {score['diff']:+.4f} [{score['lo']:+.4f}, {score['hi']:+.4f}]")
    print(E.headline_table({"valid": report}).to_string())
    return out
