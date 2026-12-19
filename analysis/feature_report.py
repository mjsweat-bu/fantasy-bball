"""Data for the feature review page: what each projection feature looks like and how it relates to
playing and scoring.

Reads a feature table built by `python -m fbb.ml.features` and writes six JSON files {rows, meta}
(catalog, roster_games, opponent_effect, context_effect, minutes_hist, rotation_cutoff) to --out.
Effects are measured on the training seasons (2022-2024), on players averaging 10+ recent minutes
(min_ewm >= 10); the P(plays) effects use the availability model's own rows (fbb.ml.evaluate.p_play_rows).
  - min_resid = minutes - min_ewm                       (minutes above / below his recent average)
  - lift      = actual stat / (per-36 rate over his last 10 games x actual minutes / 36) - 1
The roster and rotation-cutoff sections read the database (core.rosters, box scores) and rebuild the
feature table at several cutoffs, so the full run takes a few minutes.

    python analysis/feature_report.py --parquet data/ml/features_v6.parquet --run <mlflow run id> [--team 4]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # run without pip install -e
from fbb import config  # noqa: E402
from fbb.ml import evaluate as E  # noqa: E402
from fbb.league import TEAM_ID  # noqa: E402
from fbb.ml import features as F  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--parquet", default="data/ml/features_v6.parquet", help="feature table, relative to the repo root")
ap.add_argument("--run", default="", help="MLflow run id of that feature build, noted in each file")
ap.add_argument("--out", default="data/ml/feature_page", help="output folder, relative to the repo root")
ap.add_argument("--team", type=int, default=TEAM_ID, help="fantasy team_id whose roster gets the game-by-game section")
args = ap.parse_args()

ROOT = config.ROOT
PARQUET = ROOT / args.parquet
OUT = ROOT / args.out
OUT.mkdir(parents=True, exist_ok=True)
CODE = Path(__file__).read_text(encoding="utf-8")
INPUT = f"{args.parquet} (MLflow run {args.run or 'not given'}, ROTATION_MIN {F.ROTATION_MIN})"
SEASON = config.current_season()
MIN_RECENT = E.P_PLAY_MIN_EWM   # recent-minutes floor (the availability threshold), not the rotation cutoff
rng = np.random.default_rng(7)


def write(name, rows, extra_meta=()):
    meta = [{"label": "feature_report.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": INPUT},
            *extra_meta]
    clean = json.loads(pd.DataFrame(rows).to_json(orient="records", date_format="iso"))   # NaN -> null
    (OUT / f"{name}.json").write_text(json.dumps({"rows": clean, "meta": meta}), encoding="utf-8")
    print(name, len(clean))


df = pd.read_parquet(PARQUET)
tr = df[(df.split == "train") & (df.min_ewm >= MIN_RECENT)]
avail = df[(df.split == "train") & E.p_play_rows(df)]                # the availability model's training rows
pl = tr[tr.played == 1].copy()
pl["min_resid"] = pl.minutes - pl.min_ewm
pl["pts_exp"] = pl.pts_p36_l10 * pl.minutes / 36


def plays_signal(x, y):
    """0 = no separation of who plays, 1 = perfect (|2 x AUC - 1|)."""
    from sklearn.metrics import roc_auc_score
    ok = x.notna()
    if x[ok].nunique() < 2:
        return None
    return abs(2 * roc_auc_score(y[ok], x[ok]) - 1)


# ---------------------------------------------------------------- 1. catalog
cat = []
for group, feats in F.FEATURES.items():
    for f in feats:
        s = df[f]
        q = s.quantile([0.1, 0.5, 0.9])
        cat.append({
            "group": group, "feature": f, "description": feats[f],
            "blank_pct": round(100 * s.isna().mean(), 1),
            "p10": round(q[0.1], 3), "median": round(q[0.5], 3), "p90": round(q[0.9], 3),
            "plays_signal": None if (v := plays_signal(avail[f], avail.played)) is None else round(v, 3),
            "corr_minutes": round(pl[f].corr(pl.minutes, method="spearman"), 3),
            "corr_min_resid": round(pl[f].corr(pl.min_resid, method="spearman"), 3),
            "corr_pts": round(pl[f].corr(pl.pts, method="spearman"), 3),
            "same_day": f in F.SAME_DAY_FEATURES,
        })
write("catalog", cat)

# ---------------------------------------------------------------- 2. your roster, this season
from fbb.db import read_sql  # noqa: E402
roster = read_sql(f"SELECT player_id AS espn_player_id FROM core.rosters "
                  f"WHERE season = {int(SEASON)} AND team_id = {int(args.team)}")
cols = ["game_date", "player_name", "team", "opponent", "played", "minutes", "pts", "reb", "ast", "stl", "blk",
        "fg3m", "tov", "missed_streak", "played_share_l10", "min_ewm", "min_avg5", "min_trend", "pts_p36_l10",
        "fg_pct_shrunk", "ft_pct_shrunk", "usage_l10", "position", "games_since_return", "out_min_prev", "is_b2b", "days_rest", "opp_allowed_pts", "opp_pace",
        "extended", "espn_player_id"]
mine = df[(df.season == SEASON) & df.espn_player_id.isin(roster.espn_player_id)][cols].copy()
mine["game_date"] = mine.game_date.dt.strftime("%Y-%m-%d")
mine["row_id"] = mine.espn_player_id.astype(int).astype(str) + "_" + mine.game_date
for c in ["min_ewm", "min_avg5", "min_trend", "pts_p36_l10", "out_min_prev", "opp_allowed_pts", "opp_pace"]:
    mine[c] = mine[c].round(1)
for c in ["fg_pct_shrunk", "ft_pct_shrunk", "played_share_l10", "usage_l10"]:
    mine[c] = mine[c].round(3)
mine = mine.sort_values(["player_name", "game_date"])
write("roster_games", mine.drop(columns=["espn_player_id"]),
      [{"label": "Roster", "value": f"core.rosters, season {SEASON}, team_id {args.team} (as of the last refresh)"}])


# ---------------------------------------------------------------- 3. opponent effects
def lift_ci(d, stat, reps=300):
    exp = d[f"{stat}_p36_l10"] * d.minutes / 36
    a, e = d[stat].to_numpy(float), exp.to_numpy(float)
    ok = ~np.isnan(e)
    a, e = a[ok], e[ok]
    point = a.sum() / e.sum() - 1
    idx = rng.integers(0, len(a), size=(reps, len(a)))
    boots = a[idx].sum(1) / e[idx].sum(1) - 1
    return point, *np.percentile(boots, [2.5, 97.5]), len(a)


pairs = [("opp_allowed_pts", "pts"), ("opp_allowed_reb", "reb"), ("opp_allowed_ast", "ast"),
         ("opp_allowed_fg3m", "fg3m"), ("opp_forced_tov", "tov"), ("opp_own_tov", "stl"), ("opp_own_fga", "blk"),
         ("opp_own_fga", "reb"), ("opp_pace", "pts")]
opp = []
for feat, stat in pairs:
    d = pl.dropna(subset=[feat, f"{stat}_p36_l10"])
    d = d.assign(q=pd.qcut(d[feat], 5, labels=False) + 1)
    for q, g in d.groupby("q"):
        point, lo, hi, n = lift_ci(g, stat)
        opp.append({"feature": feat, "stat": stat.upper(), "pair": f"{feat} → {stat.upper()}", "quintile": int(q),
                    "feature_mean": round(g[feat].mean(), 2), "lift_pct": round(100 * point, 2),
                    "lo_pct": round(100 * lo, 2), "hi_pct": round(100 * hi, 2), "n": n})
write("opponent_effect", opp)


# ---------------------------------------------------------------- 4. schedule / team / teammates effects
def bins(s, edges, labels):
    """Bucket labels as text; blank where the value is blank or outside the edges."""
    return pd.cut(s, edges, labels=labels, right=True).astype(object).where(lambda x: x.notna())


specs = {
    "is_b2b": lambda d: d.is_b2b.map({0.0: "not b2b", 1.0: "back-to-back"}),
    "days_rest": lambda d: bins(d.days_rest, [0, 1, 2, 99], ["1 day", "2 days", "3+ days"]),
    "team_games_last7": lambda d: bins(d.team_games_last7, [-1, 2, 3, 9], ["0-2", "3", "4+"]),
    "team_game_no": lambda d: bins(d.team_game_no, [0, 20, 40, 60, 70, 82],
                                   ["1-20", "21-40", "41-60", "61-70", "71-82"]),
    "team_win_pct": lambda d: bins(d.team_win_pct, [-0.01, 0.35, 0.5, 0.65, 1], ["<35%", "35-50%", "50-65%", ">65%"]),
    "out_min_prev": lambda d: bins(d.out_min_prev, [-1, 0, 25, 50, 999], ["0", "1-25", "26-50", "51+"]),
    "is_home": lambda d: d.is_home.map({0.0: "away", 1.0: "home"}),
    "games_since_return": lambda d: bins(d.games_since_return, [-1, 0, 1, 2, 4, 10],
                                         ["0 (still out or first game back)", "1", "2", "3-4", "5-10"]).fillna("blank (no 3+ game absence)"),
    "return_absence_len": lambda d: bins(d.return_absence_len.where(d.games_since_return == 0),
                                         [2, 5, 10, 999], ["3-5 out", "6-10 out", "11+ out"]),
}
ctx = []
for feat, f in specs.items():
    a = avail.assign(b=f(avail))
    p = pl.assign(b=f(pl))
    for b in [x for x in a.b.dropna().unique()]:
        ga, gp = a[a.b == b], p[p.b == b]
        point, lo, hi, _ = lift_ci(gp, "pts") if len(gp) > 50 else (np.nan, np.nan, np.nan, 0)
        med = ga[feat].median() if feat in ga else 0
        ctx.append({"feature": feat, "bucket": b, "order": -1.0 if pd.isna(med) else float(med),
                    "n": len(ga), "p_plays_pct": round(100 * ga.played.mean(), 1),
                    "min_resid": round(gp.min_resid.mean(), 2), "pts_lift_pct": round(100 * point, 2),
                    "pts_lo_pct": round(100 * lo, 2), "pts_hi_pct": round(100 * hi, 2),
                    "same_day": feat in F.SAME_DAY_FEATURES})
ctx = sorted(ctx, key=lambda r: (r["feature"], r["order"]))
write("context_effect", ctx)

# ---------------------------------------------------------------- 5. minutes distribution (for the cutoff)
d = df[(df.season < SEASON) & df.min_ewm.notna()]
h = d.assign(b=np.floor(d.min_ewm).clip(upper=40)).groupby("b").agg(rows=("played", "size"), p_plays=("played", "mean"))
write("minutes_hist", [{"min_ewm": int(b), "rows": int(r.rows), "p_plays_pct": round(100 * r.p_plays, 1)}
                       for b, r in h.iterrows()])

# ---------------------------------------------------------------- 6. rotation cutoff: rebuild at several values
pg, ps = F.load_player_games(), F.load_player_seasons()
ORIG = F.ROTATION_MIN
cut = []
try:
    for c in (10, 12, 15, 18, 20):
        F.ROTATION_MIN = c
        b = F.build(pg, ps)
        done = b[b.season < SEASON]
        reg = done[(done.played == 1) & (done.min_ewm >= MIN_RECENT)]
        long = done[done.missed_streak >= 20]
        cut.append({
            "cutoff": c,
            "extended_rows": int(b.extended.sum()),
            "players_extended": int(b[b.extended == 1].nba_player_id.nunique()),
            "p_plays_20plus_pct": round(100 * long.played.mean(), 1),
            "rows_20plus": len(long),
            "nights_with_fresh_out_pct": round(100 * (reg.out_min_prev > 0).mean(), 1),
            "min_per_10_out": round(10 * np.polyfit(reg.out_min_prev, reg.minutes - reg.min_ewm, 1)[0], 2),
        })
finally:
    F.ROTATION_MIN = ORIG
write("rotation_cutoff", cut)
