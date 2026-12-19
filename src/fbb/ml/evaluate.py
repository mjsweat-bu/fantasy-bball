"""Per-game metrics for any projection model, with slices and cluster-bootstrap confidence intervals.

Input: a scored frame, the feature table plus predictions as pred_<column> (pred_p_play, pred_minutes,
pred_pts, ...; fbb.ml.baseline.scored builds one).

Metrics (the agreed definition of "better"; every one is a loss, lower is better):
- dev_<stat>: mean Poisson deviance of the line on games played, per counting stat, makes and attempts.
- wse_fg_pct, wse_ft_pct: squared error of the implied FG% (pred_fgm / pred_fga) and FT% on games played,
  weighted by attempts (accuracy on its own; dev_fgm mixes it with volume).
- mae_minutes: mean absolute error of minutes on games played.
- minutes distribution, when the model gives pred_minutes_p10 / _p50 / _p90 (MINUTES_Q), on games played:
  pinball_minutes_p10 / _p50 / _p90 (quantile loss) and pinball_minutes, their mean (a loss). Not losses, for
  diagnosis and the coverage check: cover_minutes_80 (share inside [p10, p90]), below_minutes_p10,
  above_minutes_p90 and width_minutes_80. Minutes are whole numbers, so a row exactly on an endpoint counts half
  inside and half outside (the three shares add up to 1).
- pplay_logloss, pplay_brier: P(plays) on the availability rows: players with min_ewm >= P_PLAY_MIN_EWM
  (last season's minutes per game stand in before his first game this season; P_PLAY_POP), without the first
  row of a stint that wasn't head-extended (played by construction). pplay_ece and a reliability table come
  from the same rows.
- ev_dev_<stat>: Poisson deviance of the expected line p_play x line on the availability rows, games missed
  included (actual 0): the number a lineup decision uses, availability and line together.
- score (compare() only): the selection number, decided before any ablation runs. The relative change in
  ev_dev over the 9 league categories (FG% and FT% each count once, as the mean of their makes and attempts),
  averaged; negative = b better. Everything else is diagnosis.

Headline: rows that exist at prediction time inside the fantasy season: not added by a stint extension
(extended = 0) and dated on or before the league's last scoring day (WINDOW_END). Every metric is also
reported on slices, each over all of the split's rows of that kind, window or not.

Confidence intervals: a two-way cluster bootstrap over game dates (a night's games share injuries, rest and
schedule) and players (a player's errors repeat all season) at once. Each resample draws dates and players with
replacement and weights every row by (times its date was drawn) x (times its player was drawn), the pigeonhole
bootstrap, slightly conservative. BOOT resamples, fixed per frame (seeded), so two models compared on the same
rows get paired intervals (compare()).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

COUNT_STATS = ["pts", "reb", "ast", "stl", "blk", "tov", "fg3m", "fgm", "fga", "ftm", "fta"]
CATEGORIES = {"pts": ["pts"], "reb": ["reb"], "ast": ["ast"], "fg3m": ["fg3m"], "stl": ["stl"], "blk": ["blk"],
              "tov": ["tov"], "fg_pct": ["fgm", "fga"], "ft_pct": ["ftm", "fta"]}
P_PLAY_MIN_EWM = 10.0      # availability rows: players averaging this many recent minutes (owner's call)
P_PLAY_POP = (f"coalesce(min_ewm, prior_min) >= {P_PLAY_MIN_EWM:g}, minus unextended stint first rows that weren't "
              "head-eligible")  # logged
BOOT = 1000
SEED = 20261217
CLUSTERS = ("game_date", "nba_player_id")
CHUNK = 4000              # rows per block in the bootstrap matrix product
EPS = 1e-6
CAL_BINS = np.linspace(0, 1, 11)
# last NBA game date inside each season's fantasy season (core.team_schedule rows with scoring_period <=
# core.seasons.final_scoring_period; 2022's league ran to the season's end). Fantasy playoffs included.
WINDOW_END = {2022: "2022-04-10", 2023: "2023-03-19", 2024: "2024-03-17", 2025: "2025-03-16",
              2026: "2026-03-15", 2027: "2027-03-14"}
MISSED_BUCKETS = {"0": (0, 0), "1-2": (1, 2), "3-5": (3, 5), "6-15": (6, 15), "16plus": (16, np.inf)}
LABELS = ["played", "minutes"] + COUNT_STATS
MINUTES_Q = {"p10": 0.1, "p50": 0.5, "p90": 0.9}     # pred_minutes_<key> -> quantile level
LOGGED_SLICES = ("headline",)   # slices logged as MLflow metrics; the full table goes in as a CSV artifact


# ---------------------------------------------------------------------------------------------- rows

def in_window(df: pd.DataFrame) -> pd.Series:
    end = pd.to_datetime(df["season"].map(WINDOW_END))
    if end.isna().any():
        raise ValueError(f"no WINDOW_END for seasons {sorted(df.loc[end.isna(), 'season'].unique())}")
    return pd.to_datetime(df["game_date"]) <= end


def biased_first_rows(df: pd.DataFrame) -> pd.Series:
    """First rows of stints the head rule didn't apply to (features.py docstring): a debut, a new signing, the first
    game after a trade. They exist only because he played (played = 1 by construction), so they carry no
    availability signal. A head-eligible stint's first row exists whether or not he played it, so it stays in
    (2026-12-18: dropping those too left "no game yet this season" with ~90% sitters, and P(plays) ~0.03 on opening
    night). Frames without `head_eligible` (feature files before v7) count every unextended first row, as before."""
    first = (df["stint_game_no"] == 1) & (df["extended"] == 0)
    if "head_eligible" in df:
        first &= df["head_eligible"].fillna(0) == 0
    return first


def p_play_rows(df: pd.DataFrame) -> pd.Series:
    """The rows P(plays) is trained and scored on: recent minutes (min_ewm, or last season's prior_min before his
    first game this season, e.g. hurt on opening night; owner 2026-12-17) at least P_PLAY_MIN_EWM, minus the biased
    first rows of stints (biased_first_rows)."""
    return (df["min_ewm"].fillna(df["prior_min"]) >= P_PLAY_MIN_EWM) & ~biased_first_rows(df)


def headline_rows(df: pd.DataFrame) -> pd.Series:
    return (df["extended"] == 0) & in_window(df)


def slices(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Named row masks. min_ewm bands: 10-15 is the band between the old (v4) and current ROTATION_MIN."""
    date = pd.to_datetime(df["game_date"])
    ms, m = df["missed_streak"], df["min_ewm"]
    tmo = df["out_min_prev"] if "out_min_prev" in df else df["out_min_tonight"]    # v7 lagged; v4-v6 same-day
    out = {"headline": headline_rows(df), "all": pd.Series(True, index=df.index),
           "extended_0": df["extended"] == 0, "extended_1": df["extended"] == 1,
           "in_window": in_window(df), "april": date.dt.month == 4}
    for name, (lo, hi) in MISSED_BUCKETS.items():
        out[f"missed_{name}"] = (ms >= lo) & (ms <= hi)
    out.update({"min_lt10": m < 10, "min_10_15": (m >= 10) & (m < 15), "min_15plus": m >= 15, "min_blank": m.isna(),
                "eliminated": df["eliminated"] == 1, "clinched_top6": df["clinched_top6"] == 1,
                "teammates_out": tmo > 0, "no_teammates_out": tmo == 0})
    seasons = sorted(df["season"].unique())
    if len(seasons) > 1:
        out.update({f"season_{s}": df["season"] == s for s in seasons})
    return {k: v.fillna(False).astype(bool) for k, v in out.items()}


# ---------------------------------------------------------------------------------------------- losses

def poisson_deviance(y, mu) -> np.ndarray:
    """Per-row Poisson deviance 2 (y log(y/mu) - (y - mu)); 0 log 0 = 0."""
    y = np.asarray(y, float)
    mu = np.clip(np.asarray(mu, float), EPS, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0, y * np.log(y / mu), 0.0)
    return 2 * (term - (y - mu))


def log_loss(y, p) -> float:
    return float(np.mean(_log_loss_rows(y, p)))


def _log_loss_rows(y, p) -> np.ndarray:
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def losses(s: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """metric -> (per-row loss, rows it applies to, row weight). Only metrics whose predictions are present."""
    out = {}
    n = len(s)
    one = np.ones(n)
    played = (s["played"] == 1).to_numpy()
    for st in COUNT_STATS:
        if f"pred_{st}" in s:
            out[f"dev_{st}"] = (poisson_deviance(s[st], s[f"pred_{st}"]), played, one)
    for pct, (mk, att) in (("fg_pct", ("fgm", "fga")), ("ft_pct", ("ftm", "fta"))):
        if f"pred_{mk}" in s and f"pred_{att}" in s:
            a = s[att].to_numpy(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                implied = (s[f"pred_{mk}"] / s[f"pred_{att}"].where(s[f"pred_{att}"] > 0)).fillna(0)
                err = implied.to_numpy(float) - s[mk].to_numpy(float) / a
            rows = played & (a > 0)
            out[f"wse_{pct}"] = (np.where(rows, err, 0.0) ** 2, rows, a)
    if "pred_minutes" in s:
        out["mae_minutes"] = (np.abs(s["minutes"].to_numpy(float) - s["pred_minutes"].to_numpy(float)), played, one)
    if all(f"pred_minutes_{k}" in s for k in MINUTES_Q):
        out.update(minutes_dist_losses(s["minutes"], {k: s[f"pred_minutes_{k}"] for k in MINUTES_Q}, played))
    if "pred_p_play" in s:
        pop = p_play_rows(s).to_numpy()
        y, p = s["played"].to_numpy(float), s["pred_p_play"].to_numpy(float)
        out["pplay_logloss"] = (_log_loss_rows(y, p), pop, one)
        out["pplay_brier"] = ((np.clip(p, 0, 1) - y) ** 2, pop, one)
        for st in COUNT_STATS:
            if f"pred_{st}" in s:
                out[f"ev_dev_{st}"] = (poisson_deviance(s[st], p * s[f"pred_{st}"].to_numpy(float)), pop, one)
    return out


def pinball(y, q_pred, q: float) -> np.ndarray:
    """Per-row quantile (pinball) loss of a level-q prediction."""
    d = np.asarray(y, float) - np.asarray(q_pred, float)
    return np.maximum(q * d, (q - 1) * d)


def minutes_dist_losses(y, preds: dict, rows: np.ndarray) -> dict:
    """Pinball losses and [p10, p90] coverage (endpoint ties count half) for losses()."""
    y = np.asarray(y, float)
    one = np.ones(len(y))
    out, pins = {}, []
    for k, q in MINUTES_Q.items():
        pins.append(pinball(y, preds[k], q))
        out[f"pinball_minutes_{k}"] = (pins[-1], rows, one)
    out["pinball_minutes"] = (np.mean(pins, axis=0), rows, one)
    lo, hi = np.asarray(preds["p10"], float), np.asarray(preds["p90"], float)
    below = (y < lo) + 0.5 * (y == lo)
    above = (y > hi) + 0.5 * (y == hi)
    out["below_minutes_p10"] = (below, rows, one)
    out["above_minutes_p90"] = (above, rows, one)
    out["cover_minutes_80"] = (1.0 - below - above, rows, one)
    out["width_minutes_80"] = (hi - lo, rows, one)
    return out


# ---------------------------------------------------------------------------------------------- bootstrap

def resamples(s: pd.DataFrame, boot: int = BOOT, seed: int = SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per cluster column (date, player): row -> cluster code, and a (boot x clusters) matrix of draws."""
    rng = np.random.default_rng(seed)
    out = []
    for col in CLUSTERS:
        codes, uniq = pd.factorize(s[col], sort=True)
        k = len(uniq)
        w = rng.multinomial(k, np.full(k, 1.0 / k), size=boot).astype(float) if boot else np.empty((0, k))
        out.append((codes, w))
    return out


def _boot(items, rs, chunk: int = CHUNK):
    """Weighted means of several (loss, applies, weight, slice) items, their row counts and bootstrap means.

    Returns means (K,), counts (K,) and replicates (boot x K; None without resamples). Each replicate weights
    row r by w_date[d_r] * w_player[p_r]; the (boot x rows) weight matrix is built a block of rows at a time.
    """
    k = len(items)
    means, counts = np.full(k, np.nan), np.zeros(k, dtype=int)
    for j, (loss, applies, weight, sl) in enumerate(items):
        m = applies & sl
        counts[j] = int(m.sum())
        if counts[j]:
            means[j] = (loss[m] * weight[m]).sum() / weight[m].sum()
    (dc, wd), (pc, wp) = rs
    if not len(wd):
        return means, counts, None
    num = np.zeros((len(wd), k))
    den = np.zeros((len(wd), k))
    for a in range(0, len(dc), chunk):
        b = min(a + chunk, len(dc))
        r = wd[:, dc[a:b]] * wp[:, pc[a:b]]                         # boot x block
        x = np.empty((b - a, 2 * k))
        for j, (loss, applies, weight, sl) in enumerate(items):
            m = applies[a:b] & sl[a:b]
            w = np.where(m, weight[a:b], 0.0)
            x[:, j] = np.where(m, loss[a:b], 0.0) * w
            x[:, k + j] = w
        y = r @ x
        num += y[:, :k]
        den += y[:, k:]
    with np.errstate(invalid="ignore", divide="ignore"):
        return means, counts, num / den


def _interval(reps: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """95% percentile interval per column of the replicates."""
    if reps is None:
        return np.full(0, np.nan), np.full(0, np.nan)
    with warnings.catch_warnings():                       # an empty slice is an all-NaN column
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanpercentile(reps, [2.5, 97.5], axis=0)
    return lo, hi


# ---------------------------------------------------------------------------------------------- reports

def calibration(s: pd.DataFrame, bins=CAL_BINS) -> pd.DataFrame:
    """Reliability table for P(plays) on the headline availability rows: count, mean predicted, share played."""
    m = p_play_rows(s) & headline_rows(s)
    p, y = s.loc[m, "pred_p_play"].to_numpy(float), s.loc[m, "played"].to_numpy(float)
    b = np.clip(np.digitize(p, bins[1:-1]), 0, len(bins) - 2)
    t = (pd.DataFrame({"bin": b, "p": p, "y": y}).groupby("bin")
           .agg(n=("y", "size"), mean_pred=("p", "mean"), share_played=("y", "mean")).reset_index())
    t["lo"], t["hi"] = bins[t["bin"]], bins[t["bin"] + 1]
    return t[["lo", "hi", "n", "mean_pred", "share_played"]]


def ece(cal: pd.DataFrame) -> float:
    """Expected calibration error: |mean predicted - share played| averaged over bins by count."""
    return float((cal["n"] * (cal["mean_pred"] - cal["share_played"]).abs()).sum() / cal["n"].sum())


def evaluate(s: pd.DataFrame, boot: int = BOOT, seed: int = SEED) -> dict:
    """Metrics on one split: {"table": slice x metric rows with mean, CI and n; "calibration"; "ece"}."""
    s = s.reset_index(drop=True)
    rs = resamples(s, boot, seed)
    ls = losses(s)
    keys, items = [], []
    for name, mask in slices(s).items():
        mk = mask.to_numpy()
        for metric, (loss, applies, weight) in ls.items():
            keys.append((name, metric))
            items.append((loss, applies, weight, mk))
    means, counts, reps = _boot(items, rs)
    lo, hi = _interval(reps)
    if reps is None:
        lo = hi = np.full(len(items), np.nan)
    table = pd.DataFrame(keys, columns=["slice", "metric"]).assign(mean=means, lo=lo, hi=hi, n=counts)
    out = {"table": table}
    if "pred_p_play" in s:
        out["calibration"] = calibration(s)
        out["ece"] = ece(out["calibration"])
    return out


def compare(a: pd.DataFrame, b: pd.DataFrame, ref: pd.DataFrame | None = None, boot: int = BOOT,
            seed: int = SEED, keys=("nba_player_id", "game_id"), allow_unmatched_headline: bool = False
            ) -> pd.DataFrame:
    """Paired comparison of two scored frames: mean(b) - mean(a) per slice and metric, and the selection
    `score`, with cluster-bootstrap CIs (negative = b better).

    Rows, labels and slices come from `ref` (default `a`): pass the same reference build to every comparison
    in an ablation, so a build with other stint extensions is judged on the same rows. Rows of ref that a or b
    lacks are left out and counted in the result's attrs; a headline row (exists at serving, in the window)
    missing from either side raises unless allow_unmatched_headline, since those rows must not depend on the
    build.
    """
    keys = list(keys)
    ref = a if ref is None else ref
    for name, f in (("ref", ref), ("a", a), ("b", b)):
        if f.duplicated(keys).any():
            raise ValueError(f"{name} has duplicate {keys}")
    base = ref[[c for c in ref.columns if not c.startswith("pred_")]]
    m = base
    for tag, f in (("A", a), ("B", b)):
        cols = keys + LABELS + [c for c in f.columns if c.startswith("pred_")]
        m = m.merge(f[cols].rename(columns=lambda c: c if c in keys else f"{tag}__{c}"), on=keys)
        for c in LABELS:
            if not np.allclose(m[c].to_numpy(float), m[f"{tag}__{c}"].to_numpy(float), equal_nan=True):
                raise ValueError(f"label {c} differs between ref and {tag.lower()} on matched rows")
    head = base.loc[headline_rows(base), keys]
    missing = {}
    for tag, f in (("a", a), ("b", b)):
        gone = head.merge(f[keys], on=keys, how="left", indicator=True)
        missing[tag] = gone.loc[gone["_merge"] == "left_only", keys]
    if not allow_unmatched_headline and any(len(v) for v in missing.values()):
        raise ValueError(f"headline rows missing: a {len(missing['a'])}, b {len(missing['b'])} "
                         f"(first: {pd.concat(missing.values()).head(5).to_dict('records')})")

    def side(tag):
        other = "B__" if tag == "A" else "A__"
        drop = [c for c in m.columns if c.startswith(other)]
        f = m.drop(columns=drop + [f"{tag}__{c}" for c in LABELS])
        return f.rename(columns=lambda c: c.removeprefix(f"{tag}__"))

    ma, mb = side("A"), side("B")
    rs = resamples(m, boot, seed)
    la, lb = losses(ma), losses(mb)
    shared = [k for k in la if k in lb]
    sl = {name: mask.to_numpy() for name, mask in slices(m).items()}
    item_keys, items = [], []
    for name, mk in sl.items():
        for metric in shared:
            (xa, applies, wt), (xb, _, _) = la[metric], lb[metric]
            item_keys.append((name, metric, "diff"))
            items.append((xb - xa, applies, wt, mk))
            if metric.startswith("ev_dev_"):
                item_keys.append((name, metric, "base"))
                items.append((xa, applies, wt, mk))
    means, counts, reps = _boot(items, rs)
    idx = {k: j for j, k in enumerate(item_keys)}
    lo, hi = _interval(reps)
    rows = []
    for (name, metric, kind), j in idx.items():
        if kind == "diff":
            rows.append({"slice": name, "metric": metric, "diff": means[j],
                         "lo": lo[j] if reps is not None else np.nan, "hi": hi[j] if reps is not None else np.nan,
                         "n": counts[j]})
    pop = p_play_rows(m).to_numpy()
    for name, mk in sl.items():
        cats = []
        for sts in CATEGORIES.values():
            js = [(idx.get((name, f"ev_dev_{s}", "diff")), idx.get((name, f"ev_dev_{s}", "base"))) for s in sts]
            if any(d is None or not counts[d] for d, _ in js):
                break
            point = np.mean([means[d] / means[b] for d, b in js])
            reps_cat = np.mean([reps[:, d] / reps[:, b] for d, b in js], axis=0) if reps is not None else None
            cats.append((point, reps_cat))
        else:
            score = float(np.mean([c[0] for c in cats]))
            if reps is not None:
                slo, shi = _interval(np.mean([c[1] for c in cats], axis=0)[:, None])
                slo, shi = slo[0], shi[0]
            else:
                slo = shi = np.nan
            rows.append({"slice": name, "metric": "score", "diff": score, "lo": slo, "hi": shi,
                         "n": int((pop & mk).sum())})
    out = pd.DataFrame(rows).sort_values(["slice", "metric"]).reset_index(drop=True)
    out.attrs.update(rows_ref=len(ref), rows_a=len(a), rows_b=len(b), matched=len(m),
                     headline_missing_a=len(missing["a"]), headline_missing_b=len(missing["b"]))
    return out


def metrics_dict(report: dict, split: str, slices_logged=LOGGED_SLICES) -> dict[str, float]:
    """MLflow metrics: <split>.<slice>.<metric> (and _lo/_hi for the headline), plus <split>.pplay_ece.

    Only the slices in slices_logged (default: the headline); None logs every slice. Each metric is a separate
    write to the tracking store, so log the full table as a CSV artifact instead (about 700 metrics per split
    took minutes over the network)."""
    t = report["table"]
    if slices_logged is not None:
        t = t[t["slice"].isin(slices_logged)]
    out = {}
    for r in t.itertuples():
        if np.isnan(r.mean):
            continue
        key = f"{split}.{r.slice}.{r.metric}"
        out[key] = float(r.mean)
        if r.slice == "headline" and not np.isnan(r.lo):
            out[f"{key}_lo"], out[f"{key}_hi"] = float(r.lo), float(r.hi)
    if "ece" in report:
        out[f"{split}.pplay_ece"] = report["ece"]
    return out


def headline_table(report: dict) -> pd.DataFrame:
    """split x metric headline means with CIs, for printing."""
    rows = {}
    for split, rep in report.items():
        t = rep["table"]
        h = t[t["slice"] == "headline"].set_index("metric")
        rows[split] = {m: f"{r['mean']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}]" for m, r in h.iterrows()}
        if "ece" in rep:
            rows[split]["pplay_ece"] = f"{rep['ece']:.4f}"
        n_played = int(h.loc["mae_minutes", "n"]) if "mae_minutes" in h.index else 0
        n_avail = int(h.loc["pplay_logloss", "n"]) if "pplay_logloss" in h.index else 0
        rows[split]["rows (played / avail)"] = f"{n_played:,} / {n_avail:,}"
    return pd.DataFrame(rows)


def reliability_figure(cal: pd.DataFrame, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--")
    ax.plot(cal["mean_pred"], cal["share_played"], marker="o", color="#2a6fdb")
    for r in cal.itertuples():
        ax.annotate(f"{r.n:,}", (r.mean_pred, r.share_played), fontsize=7, xytext=(4, -10),
                    textcoords="offset points", color="#555")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="predicted P(plays)", ylabel="share that played", title=title)
    fig.tight_layout()
    plt.close(fig)
    return fig
