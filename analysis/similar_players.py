"""Players with the same category shape, for the dashboard's Trade page ("Similar players").

A player's profile is his z-score in each of the 9 categories (trade_eval's scale: vs the top 156), taken from the
served projections (ml.player_projections, per game he plays, averaged over his upcoming games), which are steadier
than season averages. Two players are compared by the shape of the profile, not its height: the correlation of the
two z vectors, 1 = the same strengths and weaknesses. A cheaper player can therefore match a star.

How far to trust it (analysis/similar_health.py, on box-score averages of seasons 2024-2026, not on projections): from
half of a player's games the shape picks the same player out of the other half first try 39-44% of the time (guessing:
0.3%), and lookalikes chosen at mid-season (the 5 nearest among players ranked 51-200, for each top-50 star) still
matched the star's second-half shape at 0.53-0.63 (all of those cheaper players: about -0.1). Checked weekly over the
next 28 days, lookalikes averaged 0.57 and cheaper players at the star's position 0.15.
Under MIN_MATCH there is no real lookalike, and the page says so.

Reads nothing itself: build() takes fbb.ml.projections.Projections (or None, when the table is missing or stale).
"""
import numpy as np
import pandas as pd

import trade_eval as te
from trade_values import UI, zvec

MIN_MATCH = 0.75      # below this, "no close match"
MAX_RANK = 220       # a match must be worth a roster spot (12 teams x 18): deep-bench players all look alike
MIN_MINUTES = 15      # projected minutes: under this a line is mostly noise, and he isn't a trade target
LINE = {"pts": "PTS", "reb": "REB", "ast": "AST", "stl": "STL", "blk": "BLK", "tov": "TOV", "fg3m": "FG3M",
        "fgm": "FGM", "fga": "FGA", "ftm": "FTM", "fta": "FTA", "minutes": "MIN"}      # projections -> trade_eval


def profiles(rows, min_minutes=MIN_MINUTES):
    """One row per ESPN player from the projection rows (one per game): mean line, z per category, z9 and rank by z9
    (1 = best). The z pool is every projected player; only those with min_minutes+ are returned."""
    g = rows.groupby("espn_player_id")
    P = g[list(LINE)].mean().rename(columns=LINE).assign(GP=g.size())
    Z, _ = te.zscore_season(P, 1, te.CATS)
    Z = Z[Z.MIN >= min_minutes].dropna(subset=["z_" + c for c in UI]).sort_values("z9", ascending=False)
    return Z.assign(rank=np.arange(1, len(Z) + 1))


def shape_match(Z):
    """[n, n] correlation of the players' 9-category z vectors. A flat profile has no shape: it matches no one (0)."""
    x = Z[["z_" + c for c in UI]].to_numpy(dtype=float)
    x = x - x.mean(1, keepdims=True)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    x = np.divide(x, n, out=np.zeros_like(x), where=n > 1e-9)
    return np.clip(x @ x.T, -1, 1)


def payload(rows, version=None, min_match=MIN_MATCH, max_rank=MAX_RANK):
    """{version, note, min_match, players: {espn id: {rank, value, z (dashboard category order), like, nearest}}}.
    Matches rank max_rank or better. like: [[espn id, match], ...] at min_match or better, best first. nearest: his
    best match whatever it is (None when there is nobody to compare), so the page can say how far off it was."""
    Z = profiles(rows)
    ids = [int(i) for i in Z.index]
    M = shape_match(Z)
    np.fill_diagonal(M, -np.inf)
    M[:, Z["rank"].to_numpy() > max_rank] = -np.inf
    players = {}
    for i, (pid, (_, r)) in enumerate(zip(ids, Z.iterrows())):
        order = np.argsort(-M[i], kind="stable")
        players[str(pid)] = {
            "rank": int(r["rank"]), "value": round(float(r["z9"]), 2), "z": zvec(r, 2),
            "like": [[ids[j], round(float(M[i, j]), 3)] for j in order if M[i, j] >= min_match],
            "nearest": [ids[order[0]], round(float(M[i, order[0]]), 3)] if np.isfinite(M[i, order[0]]) else None,
        }
    return {"version": version, "note": None, "min_match": min_match, "players": players}


def fit_vectors(proj, ids):
    """For Breakout watch's Fit column: {pool: z vectors of every projected player (for replacement level, players
    ranked 157-180), players: {espn id: z vector}} in dashboard category order; None without projections."""
    if proj is None:
        return None
    Z = profiles(pd.DataFrame(proj.rows), min_minutes=0)
    z = {int(i): zvec(r, 2) for i, r in Z.iterrows()}
    return {"pool_size": te.POOL, "pool": list(z.values()), "players": {str(i): z[i] for i in ids if i in z}}


def build(proj, note=None):
    """payload() for loaded projections; no players and the reason in `note` when there are none to read."""
    if proj is None:
        return {"version": None, "note": note or "no projections", "min_match": MIN_MATCH, "players": {}}
    return payload(pd.DataFrame(proj.rows), str(proj.version))
