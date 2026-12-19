"""Decision-level backtest: does fbb-projection make P(win category / week) better than v0 on the league's real matchups?

    python -m fbb.ml.backtest --season 2025 --model-uri runs:/<run id>/model   # a logged model vs v0, log to MLflow
    python -m fbb.ml.backtest --season 2025 --version 3                         # a registered fbb-projection version
    python -m fbb.ml.backtest --season 2025 --version 3 --no-log --limit 6      # quick look: first 6 matchups
    python -m fbb.ml.backtest --final --version 3     # step B: test season once, pre-registered settings, guarded

What is scored. Every real matchup of the season with two teams (core.matchups: regular season and playoffs) at two
decision points, week start (the matchup period's first scoring period) and mid-week (first + half its length, rounded
down). At each, both teams' remaining week is simulated with v0 inputs and with the model's, and P(home wins each
category) and P(home wins the week) are scored against the real result (core.matchup_categories). Weeks are matchup
periods with the scoring periods core.player_days gives them, never weekdays (short opening week, 2-week periods).
Mid-week adds the real starters' stats of the days already played (core.player_days, is_starter: they sum to the
matchup totals) to the simulated rest.

Simulation, the same for both arms: analysis/lineup.py's model. Each player-game: plays ~ Bernoulli(p_play); one
gamma(lineup.SHAPE) factor on the whole line; counts Poisson; makes binomial from the drawn attempts; 3PM capped at FGM
(lineup.draw). Each day each team starts lineup.best_starters (PG SG SF PF C UT UT) from who plays, ranked by the arm's
9-cat z-score (trade_eval.zscore_season over every player rostered that day, as lineup.analyze ranks them). Results
are lineup.results (trade_eval.compare: TO lower wins; FG% / FT% from summed makes and attempts). Common random
numbers: availability uniforms, gamma factors and count uniforms are drawn once per decision and team (seeded by
season, matchup, decision point and side) and shared by both arms; counts are inverse-CDF draws from those uniforms
(draw_crn), so the arms differ only through their inputs.

Inputs as of the decision day D (asof_build, the serving builder's job done offline). features.build runs on last
season's box scores plus this season's dated before D, with one placeholder game per NBA team on date D in which
every rostered player (and one stand-in per team) appears with an empty box score. That game's rows are the "anchor"
rows: as of before D they hold everything known, including his last game's own result (availability, minutes,
rates, returns, team context, race, lagged teammates-out, make% inputs, position, prior season). A placeholder game
lists the team as its own opponent, so its opp_* columns are the team's own as-of-D profile. game_rows then makes one
row per player and remaining team game of the week: the anchor with the schedule columns of that game (SCHEDULE_COLS,
features.team_games' definitions on the published schedule: is_home, days_rest, is_b2b, team_games_last7,
team_game_no) and opp_* = the real opponent's as-of-D profile. Nothing else moves across the week: missed_streak,
days_since_played and returns stay at their day-D values (training never rolls them across games it hasn't seen).
v1 predicts each game row; v0 (no schedule inputs) predicts the anchor, from fbb.ml.baseline.inputs on the same
as-of-D build. A player's team on D = his last box-score team before D (this season, else last season). There is no
dated roster source: core.player_days.pro_team is ESPN's team when the season was fetched (2025's Luka Doncic is LAL
all season), so it is never read. Players without an NBA game in either season play in neither arm, nor does anyone
in an IR slot. A player traded after his last game before D keeps his old team until he plays for the new one; an
offseason mover keeps last season's team until his first game.

Every other input a decision on scoring period d reads: rosters and lineup slots of day d, the real starters' stats of
days before d, the published schedule (dates, opponents, home). Never a box score, lineup or result dated D or later.

Changed start/sit calls (a sanity check, never a target): on the decision day, each team's lineup = best_starters among
players with a game who aren't out (IR / no row), ranked by each arm's z-score; a call is a team-day with more such
players than lineup spots, and it changed when the two arms start different sets.

The decision-level gate (owner, 2026-12-18; gate()): per decision, the mean over the 9 categories of the Brier score of
P(home wins the category); pass iff the 95% matchup-cluster bootstrap upper bound of its mean v1 - v0 is at most
CAT_MARGIN (+0.009), with a guard: the P(win week) Brier difference v1 - v0 (point estimate) at most WEEK_GUARD (+0.01).
A model also needs held-out deviance vs the v0 bar with the CI's upper bound below 0 (checked on the projections run).

Only finished matchups count (all 9 category results present: a week in progress has none). Eligibility
(league.elig) is ESPN's season-end list, read back after the fact, the same for both arms. Only the season asked for
and the season before are read: no later season's labels, matchups or rosters.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from fbb import config
from fbb.ml import features as F

if str(config.ROOT / "analysis") not in sys.path:
    sys.path.insert(0, str(config.ROOT / "analysis"))
import lineup as L  # noqa: E402
import trade_eval as TE  # noqa: E402

LINE = TE.LINE                                        # PTS REB AST STL BLK FG3M TOV FGM FGA FTM FTA
COLS = {"PTS": "pts", "REB": "reb", "AST": "ast", "STL": "stl", "BLK": "blk", "FG3M": "fg3m", "TOV": "tov",
        "FGM": "fgm", "FGA": "fga", "FTM": "ftm", "FTA": "fta"}            # LINE -> feature-table / model columns
ESPN = {"PTS": "PTS", "REB": "REB", "AST": "AST", "STL": "STL", "BLK": "BLK", "FG3M": "3PM", "TOV": "TO",
        "FGM": "FGM", "FGA": "FGA", "FTM": "FTM", "FTA": "FTA"}            # LINE -> core.player_days stats keys
CATS = TE.SIM_CATS                                    # PTS REB AST STL BLK FG3M TOV FG% FT% (compare's order)
RESULT_STAT = {"PTS": "PTS", "REB": "REB", "AST": "AST", "STL": "STL", "BLK": "BLK", "FG3M": "3PM", "TOV": "TO",
               "FG%": "FG%", "FT%": "FT%"}            # category -> core.matchup_categories stat_name
CAT_KEY = {"PTS": "pts", "REB": "reb", "AST": "ast", "STL": "stl", "BLK": "blk", "FG3M": "fg3m", "TOV": "tov",
           "FG%": "fg_pct", "FT%": "ft_pct"}          # category -> metric / column name
TARGETS = ["week"] + [CAT_KEY[c] for c in CATS]
RESULT_Y = {"WIN": 1.0, "TIE": 0.5, "LOSS": 0.0}
ARMS = ("v0", "v1")
POINTS = ("start", "mid")
SIMS = 2000
SEED = 20261218
BOOT = 2000
STALE_BOOT = 1000
P_EPS = 1e-3            # probabilities clipped to [P_EPS, 1 - P_EPS] for log loss
CAT_MARGIN = 0.009      # gate: upper 95% bound of mean-over-categories Brier, v1 - v0, at most this
WEEK_GUARD = 0.01       # ... and the P(win week) Brier difference v1 - v0 (point estimate) at most this
EXPERIMENT = "backtests"
REL_BINS = np.linspace(0, 1, 11)
SAVE_DIR = F.OUT_DIR / "backtest"     # git-ignored (data/)
PLACEHOLDER = "asof:"                 # game_id prefix of the day-D placeholder games
SCHEDULE_COLS = ["is_home", "days_rest", "is_b2b", "team_games_last7", "team_game_no"]
OPP_COLS = list(F.FEATURES["opponent"])
PG_COLS = ["season", "game_id", "game_date", "nba_player_id", "espn_player_id", "player_name", "team", "opponent",
           "is_home", "result", "minutes", "pts", "reb", "oreb", "ast", "stl", "blk", "tov", "fg3m", "fgm", "fga",
           "ftm", "fta"]


# ---------------------------------------------------------------------------------------------- data

@dataclass
class League:
    """One season of the fantasy league, as the backtest reads it (load_league; tests build one by hand).
    matchups: matchup_id, matchup_period, home_team_id, away_team_id, is_playoff.
    results: matchup_id, team_id, stat_name, result (WIN / LOSS / TIE), the nine categories.
    days: core.player_days rows: scoring_period, matchup_period, team_id, player_id, lineup_slot, is_starter, LINE.
    sp0, date0: a scoring period and its date (scoring periods are consecutive days).
    elig: ESPN player id -> eligible lineup slots (lineup.SLOT_OF_ID names).
    nba_id: ESPN player id -> NBA player id (ref.player_xwalk)."""
    season: int
    matchups: pd.DataFrame
    results: pd.DataFrame
    days: pd.DataFrame
    sp0: int
    date0: pd.Timestamp
    elig: dict
    nba_id: dict | None = None

    def date(self, sp: int) -> pd.Timestamp:
        return pd.Timestamp(self.date0) + pd.Timedelta(days=int(sp) - int(self.sp0))

    def sp(self, dates) -> np.ndarray:
        return int(self.sp0) + (pd.to_datetime(pd.Series(dates)) - pd.Timestamp(self.date0)).dt.days.to_numpy()


def load_league(season: int) -> League:
    """The season's matchups, results, player days, calendar, eligibility and id crosswalk (read-only)."""
    from fbb.db import read_sql

    s = int(season)
    matchups = read_sql(f"""SELECT matchup_id, matchup_period, home_team_id, away_team_id, is_playoff
        FROM core.matchups WHERE season = {s} AND away_team_id IS NOT NULL ORDER BY matchup_period, matchup_id""")
    results = read_sql(f"""SELECT matchup_id, team_id, stat_name, result FROM core.matchup_categories
        WHERE season = {s} AND result IS NOT NULL""")
    cols = ", ".join(f"coalesce((stats ->> '{e}')::float, 0) AS \"{c}\"" for c, e in ESPN.items())
    days = read_sql(f"""SELECT scoring_period, matchup_period, team_id, player_id, lineup_slot, is_starter, {cols}
        FROM core.player_days WHERE season = {s}""")
    cal = read_sql(f"SELECT scoring_period, game_date FROM ref.espn_scoring_dates WHERE season = {s}")
    cal["game_date"] = pd.to_datetime(cal["game_date"])
    first = cal.loc[cal["scoring_period"].idxmin()]
    league = League(s, matchups, results, days, int(first["scoring_period"]), first["game_date"], {})
    if (league.sp(cal["game_date"]) != cal["scoring_period"].to_numpy()).any():
        raise ValueError(f"season {s}: scoring periods are not consecutive days")
    el = read_sql(f"SELECT player_id, payload #> '{{player,eligibleSlots}}' AS slots FROM raw.espn_players WHERE season = {s}")
    league.elig = {int(p): {L.SLOT_OF_ID[x] for x in (json.loads(v) if isinstance(v, str) else v or []) if x in L.SLOT_OF_ID}
                   for p, v in zip(el["player_id"], el["slots"])}
    xw = read_sql("SELECT espn_player_id, nba_player_id FROM ref.player_xwalk")
    league.nba_id = {int(e): int(n) for e, n in zip(xw["espn_player_id"], xw["nba_player_id"])}
    return league


def decision_points(league: League) -> list[tuple]:
    """(matchup_period, point, d, lo, hi) per decision: d = the decision's scoring period, lo..hi the period's days."""
    per = league.days.groupby("matchup_period")["scoring_period"].agg(["min", "max"]).sort_index()
    return [(int(mp), point, int(d), int(lo), int(hi)) for mp, (lo, hi) in per.iterrows()
            for point, d in zip(POINTS, (lo, lo + (hi - lo + 1) // 2))]


# ---------------------------------------------------------------------------------------------- as-of-D builder

def _prep(pg: pd.DataFrame) -> pd.DataFrame:
    pg = pg[[c for c in PG_COLS if c in pg]].copy()
    pg["game_date"] = pd.to_datetime(pg["game_date"])
    pg["game_id"] = pg["game_id"].astype(str)
    return pg


def season_schedule(pg: pd.DataFrame, season: int, conferences: dict | None = None) -> pd.DataFrame:
    """The published schedule: one row per team game of the season (game_id, team, game_date, opponent) with
    SCHEDULE_COLS as features.team_games computes them. Reads dates, teams and home/away only."""
    s = _prep(pg[pg["season"] == season])
    s["minutes"] = pd.to_numeric(s["minutes"], errors="coerce").fillna(0.0)
    tg = F.team_games(s, conferences)
    out = tg[["season", "game_id", "team", "game_date", "opponent"] + SCHEDULE_COLS].copy()
    out["is_home"] = out["is_home"].astype(float)
    return out


def teams_asof(pg: pd.DataFrame, season: int, D, nba_ids) -> pd.DataFrame:
    """nba_player_id, espn_player_id, player_name, team on day D: his last box-score team before D, this season
    else last season. Players with no game in either season are left out."""
    h = pg[pg["season"].isin([season - 1, season]) & (pd.to_datetime(pg["game_date"]) < pd.Timestamp(D))
           & pg["nba_player_id"].isin(list(nba_ids))]
    h = h.sort_values(["season", "game_date"], kind="stable").drop_duplicates("nba_player_id", keep="last")
    return h[["nba_player_id", "espn_player_id", "player_name", "team"]].reset_index(drop=True)


def asof_build(pg: pd.DataFrame, player_seasons: pd.DataFrame, positions, season: int, D, who: pd.DataFrame,
               conferences: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(build, anchors): features.build on last season's box scores and this season's dated before D, plus one
    placeholder game per team of the season on D in which every player of `who` (nba_player_id, espn_player_id,
    player_name, team) and one stand-in per team appear with an empty box score; anchors = the build's rows of those
    games (stand-ins included: their opp_* are the team's own as-of-D profile). No box score dated D or later is read."""
    D = pd.Timestamp(D)
    pg = _prep(pg)
    base = pg[(pg["season"] == season - 1) | ((pg["season"] == season) & (pg["game_date"] < D))]
    teams = sorted(set(pg.loc[pg["season"] == season, "team"]))
    stand = pd.DataFrame({"nba_player_id": -np.arange(1, len(teams) + 1), "espn_player_id": np.nan,
                          "player_name": [f"stand-in {t}" for t in teams], "team": teams})
    ph = pd.concat([stand, who[["nba_player_id", "espn_player_id", "player_name", "team"]]], ignore_index=True)
    ph = ph.assign(season=season, game_id=PLACEHOLDER + ph["team"], game_date=D, opponent=ph["team"], is_home=True,
                   result=None, **{c: 0.0 for c in PG_COLS[10:]})
    df = F.build(pd.concat([base, ph[PG_COLS]], ignore_index=True), player_seasons, positions, conferences)
    anchors = df[(df["season"] == season) & df["game_id"].astype(str).str.startswith(PLACEHOLDER)
                 & df["nba_player_id"].isin(ph["nba_player_id"])]     # not the tail-extended rows of everyone else
    return df, anchors


def game_rows(anchors: pd.DataFrame, schedule: pd.DataFrame, lo, hi) -> pd.DataFrame:
    """One row per anchor player (stand-ins dropped) x his team's games dated lo..hi: the anchor's columns with that
    game's id, date, opponent and SCHEDULE_COLS, and opp_* = the opponent's as-of-D profile (its stand-in's)."""
    prof = anchors[anchors["nba_player_id"] < 0].set_index("team")[OPP_COLS]
    g = schedule[(schedule["game_date"] >= pd.Timestamp(lo)) & (schedule["game_date"] <= pd.Timestamp(hi))]
    a = anchors[anchors["nba_player_id"] > 0].drop(columns=["game_id", "game_date", "opponent"] + SCHEDULE_COLS + OPP_COLS)
    out = a.merge(g[["game_id", "team", "game_date", "opponent"] + SCHEDULE_COLS], on="team", how="inner")
    out = out.merge(prof.rename_axis("opponent").reset_index(), on="opponent", how="left")
    return out[list(anchors.columns)].reset_index(drop=True)


# ---------------------------------------------------------------------------------------------- day inputs

@dataclass
class DayInputs:
    """What one decision day reads per arm. games: (ESPN id, scoring period) -> {arm: (p_play, line [LINE])};
    vals: arm -> {ESPN id: 9-cat z-score}."""
    games: dict
    vals: dict


def z9(lines: pd.DataFrame) -> dict:
    """{ESPN id: 9-cat z-score} of per-game lines (index ESPN id, COLS columns) over that pool."""
    if lines.empty:
        return {}
    pool = pd.DataFrame(lines[[COLS[c] for c in LINE]].to_numpy(float), columns=LINE, index=lines.index).assign(GP=1.0)
    z, _ = TE.zscore_season(pool, 0, TE.CATS)
    return z["z9"].fillna(0.0).to_dict()                # a degenerate pool (no spread) ranks nobody


def day_inputs(league: League, games: pd.DataFrame, anchor_preds: dict, game_preds: dict) -> DayInputs:
    """games: game rows (espn_player_id, game_date); game_preds: arm -> predictions on them (same index, p_play and
    COLS); anchor_preds: arm -> predictions per player (index ESPN id), for the z-scores."""
    sp = league.sp(games["game_date"])
    pid = games["espn_player_id"].astype("int64").to_numpy()
    out = {}
    for arm, pr in game_preds.items():
        p = pr.loc[games.index, "p_play"].to_numpy(float)
        ln = np.clip(np.nan_to_num(pr.loc[games.index, [COLS[c] for c in LINE]].to_numpy(float)), 0, None)
        for i in range(len(games)):
            out.setdefault((int(pid[i]), int(sp[i])), {})[arm] = (float(p[i]), ln[i])
    return DayInputs(out, {arm: z9(pr) for arm, pr in anchor_preds.items()})


# ---------------------------------------------------------------------------------------------- simulation

def poisson_inv(u, lam) -> np.ndarray:
    """Poisson inverse CDF: the smallest k with P(X <= k) >= u, elementwise (u in [0, 1), lam >= 0)."""
    u, lam = np.broadcast_arrays(np.asarray(u, float), np.asarray(lam, float))
    shape = u.shape
    u, lam = u.ravel(), lam.ravel().copy()
    k = np.zeros(u.size)
    p = np.exp(-lam)
    cdf = p.copy()
    act = np.flatnonzero(u > cdf)
    n = 0
    while act.size:
        n += 1
        p[act] *= lam[act] / n
        cdf[act] += p[act]
        k[act] += 1
        act = act[(u[act] > cdf[act]) & (p[act] > 0)]
    return k.reshape(shape)


def draw_crn(means, g, u) -> np.ndarray:
    """lineup.draw with its random numbers passed in: means [..., LINE] per-game line, g [...] the gamma factor,
    u [..., LINE] uniforms. Counts are Poisson(means x g) by inverse CDF, makes Binomial(drawn attempts, the line's
    make%), 3PM capped at FGM. Monotone in the means for fixed (g, u), so two arms sharing (g, u) are paired."""
    means = np.asarray(means, float)
    shape = means.shape[:-1]
    lam = means * np.asarray(g, float)[..., None]
    out = np.zeros(means.shape)
    for c in LINE:
        if c not in ("FGM", "FTM"):
            out[..., L.I[c]] = poisson_inv(u[..., L.I[c]], lam[..., L.I[c]]).reshape(shape)
    for m, a in (("FGM", "FGA"), ("FTM", "FTA")):
        pct = np.divide(means[..., L.I[m]], means[..., L.I[a]], out=np.zeros(shape), where=means[..., L.I[a]] > 0)
        out[..., L.I[m]] = stats.binom.ppf(np.clip(u[..., L.I[m]], 1e-12, None), out[..., L.I[a]], np.clip(pct, 0, 1))
    out[..., L.I["FG3M"]] = np.minimum(out[..., L.I["FG3M"]], out[..., L.I["FGM"]])
    return out


def lineup_masks(players, val, avail) -> np.ndarray:
    """avail [S, D, n] (plays and has a game) -> starters [S, D, n]: lineup.best_starters on each distinct pattern."""
    S, D, n = avail.shape
    if n == 0:
        return avail.copy()
    uniq, inv = np.unique(avail.reshape(-1, n), axis=0, return_inverse=True)
    sol = np.zeros_like(uniq)
    for k, row in enumerate(uniq):
        sol[k, L.best_starters(players, val, row)] = True
    return sol[np.asarray(inv).reshape(-1)].reshape(S, D, n)


@dataclass
class Side:
    """One team at a decision: players (lineup.best_starters dicts), has_game [n, days], per-arm line [n, days, LINE],
    p_play [n, days] and z-score value [n]."""
    team_id: int
    player_ids: np.ndarray
    players: list
    has_game: np.ndarray
    arms: dict
    no_row: int


def random_numbers(key, sims: int, days: int, n: int) -> dict:
    """The decision's random numbers for one team, shared by every arm (common random numbers)."""
    rng = np.random.default_rng(key)
    return {"avail": rng.random((sims, days, n)), "gamma": rng.gamma(L.SHAPE, 1 / L.SHAPE, (sims, days, n)),
            "u": rng.random((sims, days, n, len(LINE)))}


def sim_side(side: Side, arm: str, rn: dict) -> np.ndarray:
    """Simulated totals [S, LINE] of one team over the decision's remaining days."""
    a, hg = side.arms[arm], side.has_game
    S = rn["avail"].shape[0]
    j, k = np.nonzero(hg)
    if not len(j):
        return np.zeros((S, len(LINE)))
    avail = (rn["avail"] < a["pp"].T[None]) & hg.T[None]
    mask = lineup_masks(side.players, a["val"], avail)
    means = np.broadcast_to(a["line"][j, k], (S, len(j), len(LINE)))
    draws = draw_crn(means, rn["gamma"][:, k, j], rn["u"][:, k, j])
    return (draws * mask[:, k, j][..., None]).sum(1)


def team_side(league: League, day: DayInputs, team_id: int, d: int, days: list) -> Side:
    r = league.days[(league.days["scoring_period"] == d) & (league.days["team_id"] == team_id)]
    pids = r["player_id"].astype(int).to_numpy()
    ir = (r["lineup_slot"] == "IR").to_numpy()
    n, nd = len(pids), len(days)
    has_game = np.array([[(int(p), k) in day.games for k in days] for p in pids], bool).reshape(n, nd)
    arms = {}
    for arm in day.vals:
        line, pp = np.zeros((n, nd, len(LINE))), np.zeros((n, nd))
        for j, p in enumerate(pids):
            for t, k in enumerate(days):
                g = day.games.get((int(p), k))
                if g is not None:
                    pp[j, t] = 0.0 if ir[j] else g[arm][0]
                    line[j, t] = g[arm][1]
        arms[arm] = {"line": line, "pp": pp, "val": np.array([day.vals[arm].get(int(p), -99.0) for p in pids])}
    players = [{"elig": league.elig.get(int(p), set())} for p in pids]
    return Side(team_id, pids, players, has_game, arms, sum(int(p) not in day.vals.get(ARMS[0], {}) for p in pids))


def actual_totals(league: League, team_id: int, lo: int, d: int) -> np.ndarray:
    """Real starters' totals [LINE] of team_id over scoring periods lo .. d - 1."""
    x = league.days
    x = x[(x["team_id"] == team_id) & (x["scoring_period"] >= lo) & (x["scoring_period"] < d) & x["is_starter"].astype(bool)]
    return x[LINE].sum().to_numpy(float)


def finished(league: League, matchups: pd.DataFrame) -> pd.DataFrame:
    """The matchups with all 9 category results for both teams (a week in progress has none yet)."""
    r = league.results[league.results["stat_name"].isin(RESULT_STAT.values())]
    n = r.groupby(["matchup_id", "team_id"])["stat_name"].nunique()
    full = n[n == len(CATS)].reset_index().groupby("matchup_id")["team_id"].nunique()
    return matchups[matchups["matchup_id"].isin(full[full == 2].index)]


def truth(league: League, matchup_id: int, team_id: int) -> dict:
    """Real result for team_id: target -> 1 win / 0.5 tie / 0 loss (week: more categories won than lost)."""
    r = league.results[(league.results["matchup_id"] == matchup_id) & (league.results["team_id"] == team_id)]
    res = dict(zip(r["stat_name"], r["result"]))
    y = {CAT_KEY[c]: RESULT_Y[res[RESULT_STAT[c]]] for c in CATS}
    w, lo = sum(v == 1 for v in y.values()), sum(v == 0 for v in y.values())
    return {"week": 1.0 if w > lo else 0.5 if w == lo else 0.0, **y}


def changed_call(side: Side) -> tuple[int, int]:
    """(call, changed) for the decision day: a choice exists and the arms start different sets."""
    if not side.has_game.size:
        return 0, 0
    avail = side.has_game[:, 0] & (side.arms[ARMS[0]]["pp"][:, 0] > 0)
    if avail.sum() <= len(L.SLOTS):
        return 0, 0
    sets = [set(L.best_starters(side.players, side.arms[a]["val"], avail).tolist()) for a in ARMS]
    return 1, int(sets[0] != sets[1])


def decide(league: League, day: DayInputs, m, point: str, d: int, lo: int, hi: int, sims: int = SIMS,
           seed: int = SEED) -> dict:
    """One matchup at one decision point: per-arm P(home wins) of the week and each category, plus the truth."""
    days = list(range(d, hi + 1))
    teams = (int(m.home_team_id), int(m.away_team_id))
    sides = [team_side(league, day, t, d, days) for t in teams]
    base = [actual_totals(league, t, lo, d) for t in teams]
    rns = [random_numbers([seed, league.season, int(m.matchup_id), POINTS.index(point), k], sims, len(days),
                          len(s.player_ids)) for k, s in enumerate(sides)]
    out = {"matchup_id": int(m.matchup_id), "matchup_period": int(m.matchup_period), "point": point, "d": d,
           "days": len(days), "is_playoff": bool(m.is_playoff), "no_row": sides[0].no_row + sides[1].no_row}
    out.update({f"y_{k}": v for k, v in truth(league, int(m.matchup_id), teams[0]).items()})
    for side, t in zip(("home", "away"), teams):
        out.update({f"a_{COLS[c]}_{side}": v for c, v in zip(LINE, actual_totals(league, t, lo, hi + 1))})
    for arm in day.vals:
        tot = [b + sim_side(s, arm, rn) for b, s, rn in zip(base, sides, rns)]
        r, win, _ = L.results(tot[0], tot[1])
        out[f"p_week_{arm}"] = float(win.mean())
        for side, t in zip(("home", "away"), tot):           # expected final totals: a diagnostic, not scored
            out.update({f"e_{COLS[c]}_{side}_{arm}": float(v) for c, v in zip(LINE, t.mean(0))})
        for c, p in zip(CATS, ((r > 0) + 0.5 * (r == 0)).mean(0)):
            out[f"p_{CAT_KEY[c]}_{arm}"] = float(p)
    calls = [changed_call(s) for s in sides] if set(ARMS) <= set(day.vals) else [(0, 0)]
    out["calls"], out["changed"] = sum(c for c, _ in calls), sum(x for _, x in calls)
    return out


def backtest_day(league: League, day: DayInputs, points: list, matchups: pd.DataFrame, sims: int = SIMS,
                 seed: int = SEED) -> list[dict]:
    """decide() for every matchup of each (matchup_period, point, d, lo, hi) decision made on one day."""
    out = []
    for mp, point, d, lo, hi in points:
        for m in matchups[matchups["matchup_period"] == mp].itertuples():
            out.append(decide(league, day, m, point, d, lo, hi, sims, seed))
    return out


# ---------------------------------------------------------------------------------------------- scoring

def brier(p, y) -> np.ndarray:
    return (np.asarray(p, float) - np.asarray(y, float)) ** 2


def logloss(p, y) -> np.ndarray:
    p, y = np.clip(np.asarray(p, float), P_EPS, 1 - P_EPS), np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def paired_ci(diff, cluster, boot: int = BOOT, seed: int = SEED) -> tuple[float, float, float]:
    """Mean of diff and its 95% cluster-bootstrap interval (clusters resampled whole, e.g. matchups)."""
    g = pd.DataFrame({"d": np.asarray(diff, float), "c": np.asarray(cluster)}).groupby("c")["d"].agg(["sum", "count"])
    mean = float(g["sum"].sum() / g["count"].sum())
    if not boot:
        return mean, np.nan, np.nan
    w = np.random.default_rng(seed).multinomial(len(g), np.full(len(g), 1 / len(g)), size=boot)
    reps = (w @ g["sum"].to_numpy()) / (w @ g["count"].to_numpy())
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return mean, float(lo), float(hi)


def score_table(dec: pd.DataFrame, boot: int = BOOT, seed: int = SEED) -> pd.DataFrame:
    """Per target and loss: mean for v0 and v1, v1 - v0 with its paired 95% CI over matchups, n decisions."""
    rows = []
    for t in TARGETS:
        y = dec[f"y_{t}"]
        for name, fn in (("brier", brier), ("logloss", logloss)):
            l0, l1 = fn(dec[f"p_{t}_v0"], y), fn(dec[f"p_{t}_v1"], y)
            mean, lo, hi = paired_ci(l1 - l0, dec["matchup_id"], boot, seed)
            rows.append({"target": t, "loss": name, "v0": l0.mean(), "v1": l1.mean(), "diff": mean, "lo": lo,
                         "hi": hi, "n": len(dec)})
    return pd.DataFrame(rows)


def segments(dec: pd.DataFrame) -> pd.DataFrame:
    """P(win week) Brier by segment (point estimates): decision point, regular season vs playoffs, and the week-1
    start (opening night: offseason movers still carry last season's team, there being no dated roster source)."""
    w1 = (dec["matchup_period"] == dec["matchup_period"].min()) & (dec["point"] == "start")
    segs = {"all": dec.index == dec.index, "start": dec["point"] == "start", "mid": dec["point"] == "mid",
            "regular": ~dec["is_playoff"].astype(bool), "playoffs": dec["is_playoff"].astype(bool),
            "week1_start": w1, "not_week1_start": ~w1}
    rows = []
    for name, mk in segs.items():
        s = dec[mk]
        if len(s):
            rows.append({"segment": name, "n": len(s), "v0": brier(s["p_week_v0"], s["y_week"]).mean(),
                         "v1": brier(s["p_week_v1"], s["y_week"]).mean()})
    return pd.DataFrame(rows).assign(diff=lambda t: t["v1"] - t["v0"])


def category_brier(dec: pd.DataFrame, arm: str) -> np.ndarray:
    """Per decision: the mean over the 9 categories of the Brier score of P(home wins the category)."""
    return np.mean([brier(dec[f"p_{CAT_KEY[c]}_{arm}"], dec[f"y_{CAT_KEY[c]}"]) for c in CATS], axis=0)


def gate(dec: pd.DataFrame, boot: int = BOOT, seed: int = SEED, cat_margin: float = CAT_MARGIN,
         week_guard: float = WEEK_GUARD) -> dict:
    """The decision-level gate (module docstring): mean category Brier v1 - v0 with its matchup-cluster 95% CI,
    pass iff the upper bound <= cat_margin and the P(win week) Brier difference <= week_guard."""
    c0, c1 = category_brier(dec, "v0"), category_brier(dec, "v1")
    diff, lo, hi = paired_ci(c1 - c0, dec["matchup_id"], boot, seed)
    week = float((brier(dec["p_week_v1"], dec["y_week"]) - brier(dec["p_week_v0"], dec["y_week"])).mean())
    return {"cat_v0": float(c0.mean()), "cat_v1": float(c1.mean()), "diff": diff, "lo": lo, "hi": hi,
            "cat_margin": cat_margin, "week_diff": week, "week_guard": week_guard,
            "passes": bool(hi <= cat_margin and week <= week_guard)}


def reliability(dec: pd.DataFrame, bins=REL_BINS) -> pd.DataFrame:
    """Per target and arm, binned predicted probability vs the observed result rate."""
    rows = []
    for t in TARGETS:
        for arm in ARMS:
            p, y = dec[f"p_{t}_{arm}"].to_numpy(), dec[f"y_{t}"].to_numpy()
            b = np.clip(np.digitize(p, bins[1:-1]), 0, len(bins) - 2)
            for k in np.unique(b):
                rows.append({"target": t, "arm": arm, "bin": f"{bins[k]:.1f}-{bins[k + 1]:.1f}",
                             "p_mean": p[b == k].mean(), "y_mean": y[b == k].mean(), "n": int((b == k).sum())})
    return pd.DataFrame(rows)


def reliability_figure(rel: pd.DataFrame, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 5, figsize=(17, 7), sharex=True, sharey=True)
    for ax, t in zip(axes.ravel(), TARGETS):
        ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls="--")
        for arm, color in zip(ARMS, ("tab:blue", "tab:orange")):
            s = rel[(rel["target"] == t) & (rel["arm"] == arm)]
            ax.scatter(s["p_mean"], s["y_mean"], s=10 + s["n"], color=color, alpha=0.7, label=arm)
            ax.plot(s["p_mean"], s["y_mean"], color=color, lw=0.8)
        ax.set_title(t)
    axes[0, 0].legend()
    fig.suptitle(title)
    fig.supxlabel("predicted P(home wins)")
    fig.supylabel("observed (win 1, tie 0.5)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------------- staleness

def staleness(ref_rows: pd.DataFrame, own: dict, asof: pd.DataFrame, boot: int = STALE_BOOT) -> pd.DataFrame:
    """What predicting from day D costs, per decision point: each game in a decision's window [D, period end] scored
    from its own row of the full build (own: arm -> predictions on ref_rows, same index) and from the as-of-D row
    (asof: point, nba_player_id, game_id and pred_<col>_<arm>). Rows: fbb.ml.evaluate.compare's headline score
    (relative ev_dev, negative = b better) for as-of-D vs own row per arm, and v1 vs v0 on each."""
    from fbb.ml import evaluate as E

    pcols = ["p_play", "minutes"] + E.COUNT_STATS
    key = ["nba_player_id", "game_id"]
    rows = []
    for point in POINTS:
        a = asof[asof["point"] == point]
        if a.empty:
            continue
        ref = ref_rows.reset_index().merge(a[key], on=key, how="inner").set_index("index")
        got = ref[key].reset_index().merge(a, on=key, how="left").set_index("index")
        scored = {}
        for arm in ARMS:
            scored[(arm, "own")] = ref.join(own[arm].loc[ref.index, pcols].add_prefix("pred_"))
            scored[(arm, "asof")] = ref.join(got[[f"pred_{c}_{arm}" for c in pcols]].set_axis(
                [f"pred_{c}" for c in pcols], axis=1))
        for name, x, y in (("v1 as-of-D vs own row", ("v1", "own"), ("v1", "asof")),
                           ("v0 as-of-D vs own row", ("v0", "own"), ("v0", "asof")),
                           ("v1 vs v0, own rows", ("v0", "own"), ("v1", "own")),
                           ("v1 vs v0, as-of-D rows", ("v0", "asof"), ("v1", "asof"))):
            s = E.compare(scored[x], scored[y], ref=ref, boot=boot)
            r = s[(s["slice"] == "headline") & (s["metric"] == "score")].iloc[0]
            rows.append({"point": point, "comparison": name, "score": r["diff"], "lo": r["lo"], "hi": r["hi"],
                         "n": int(r["n"]), "rows": len(ref)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- models

def v0_bar(df: pd.DataFrame):
    """The v0 bar (fbb.ml.baseline.build_bar, as in the projections compare) and its inputs on df."""
    from fbb.ml import baseline as B

    x = B.inputs(df, F.load_player_seasons())
    *_, bar = B.build_bar(df, x, splits=("valid",), boot=0)
    return bar, x


def load_model(version: int | None = None, model_uri: str | None = None):
    """(pyfunc, uri, run id, label): a logged model by URI (runs:/<id>/model) or fbb-projection `version` (default:
    the latest) from the registry. Refuses a model fit on another feature version."""
    import mlflow

    from fbb.ml import pyfunc as P
    from fbb.ml import tracking

    tracking.configure()
    client = mlflow.MlflowClient()
    if model_uri:
        if not model_uri.startswith("runs:/"):
            raise ValueError("model_uri must look like runs:/<run id>/model")
        run_id, uri, label = model_uri.split("/")[1], model_uri, f"run {model_uri.split('/')[1][:8]}"
    else:
        if version is None:
            version = max(int(v.version) for v in client.search_model_versions(f"name = '{P.MODEL_NAME}'"))
        run_id = client.get_model_version(P.MODEL_NAME, str(version)).run_id
        uri, label = f"models:/{P.MODEL_NAME}/{version}", f"{P.MODEL_NAME} v{version}"
    fv = client.get_run(run_id).data.tags.get("feature_version")
    if fv is not None and str(fv) != str(F.FEATURE_VERSION):
        raise ValueError(f"{label} was fit on features v{fv}, this build is v{F.FEATURE_VERSION}")
    return mlflow.pyfunc.load_model(uri), uri, run_id, label


def predict(model, rows: pd.DataFrame) -> pd.DataFrame:
    """The pyfunc on feature rows (serving guard included), same index."""
    from fbb.ml import pyfunc as P

    inner = model.unwrap_python_model().model
    out = model.predict(P.serving_frame(rows, inner.features, P.fallback_columns(inner)))
    out.index = rows.index
    return out


# ---------------------------------------------------------------------------------------------- run

def run(season: int, version: int | None = None, model_uri: str | None = None, sims: int = SIMS, seed: int = SEED,
        boot: int = BOOT, stale_boot: int = STALE_BOOT, limit: int | None = None, log: bool = True,
        features_dir=F.OUT_DIR, final_version: int | None = None) -> dict:
    from fbb.ml import baseline as B
    from fbb.ml import evaluate as E
    from fbb.ml import models as M

    season = int(season)
    split = F.SPLITS.get(season, "live")
    if split == "train":
        raise ValueError(f"{season} is a training season")
    if split == "test" and final_version is None:
        raise ValueError(f"{season} is the test season: read it only through the guarded step B, "
                         "python -m fbb.ml.backtest --final --version N")
    path = features_dir / M.CURRENT
    full = pd.read_parquet(path)
    full = full[full["season"] <= season].reset_index(drop=True)     # never a later season
    print(f"features {path.name}: {len(full):,} rows, seasons {sorted(int(s) for s in full['season'].unique())}")
    bar, x_full = v0_bar(full)
    model, uri, model_run, label = load_model(version, model_uri)
    own_rows = full[full["season"] == season]
    own = {"v0": bar.predict(x_full.loc[own_rows.index]), "v1": predict(model, own_rows)}
    league = load_league(season)
    pg = F.load_player_games(first=season - 1, last=season)
    ps, positions = F.load_player_seasons(), F.load_positions()
    sched = season_schedule(pg, season)
    ms = finished(league, league.matchups).sort_values(["matchup_period", "matchup_id"])
    if len(ms) < len(league.matchups):
        print(f"{len(league.matchups) - len(ms)} matchups without all results (in progress) left out")
    if limit:
        ms = ms.head(limit)
    pts = [p for p in decision_points(league) if p[0] in set(ms["matchup_period"])]
    by_day = {}
    for p in pts:
        by_day.setdefault(p[2], []).append(p)
    print(f"{len(ms)} matchups, {len(pts)} decision points on {len(by_day)} days; {sims} sims per decision")
    pcols = ["p_play", "minutes"] + E.COUNT_STATS
    dec, asof, fallback = [], [], 0
    for i, (d, day_pts) in enumerate(sorted(by_day.items())):
        D = league.date(d)
        roster = league.days.loc[league.days["scoring_period"] == d, "player_id"].astype(int).unique()
        espn_of = {league.nba_id[p]: p for p in roster if p in league.nba_id}
        who = teams_asof(pg, season, D, espn_of).assign(espn_player_id=lambda t: t["nba_player_id"].map(espn_of))
        build, anchors = asof_build(pg, ps, positions, season, D, who)
        end = league.date(max(p[4] for p in day_pts))
        games = game_rows(anchors, sched, D, end)
        real = anchors[anchors["nba_player_id"] > 0]
        a1 = predict(model, real)
        a0 = bar.predict(B.inputs(build, ps).loc[real.index])
        g1 = predict(model, games)
        g0 = a0.set_axis(real["espn_player_id"].astype("int64").to_numpy()).loc[
            games["espn_player_id"].astype("int64").to_numpy()].set_axis(games.index)
        fallback += int(E.biased_first_rows(real).sum())
        espn = real["espn_player_id"].astype("int64").to_numpy()
        day = day_inputs(league, games, {"v0": a0.set_axis(espn), "v1": a1.set_axis(espn)}, {"v0": g0, "v1": g1})
        dec += backtest_day(league, day, day_pts, ms, sims, seed)
        for mp, point, _, lo, hi in day_pts:
            w = games["game_date"] <= league.date(hi)
            asof.append(games.loc[w, ["nba_player_id", "game_id"]].assign(
                point=point, **{f"pred_{c}_v0": g0.loc[w, c] for c in pcols}, **{f"pred_{c}_v1": g1.loc[w, c] for c in pcols}))
        print(f"  day {d} ({D.date()}): {len(real)} players, {len(games)} game rows, "
              f"{int(E.biased_first_rows(real).sum())} on the P(plays) fallback; decisions {len(dec)} [{i + 1}/{len(by_day)}]",
              flush=True)
    dec = pd.DataFrame(dec)
    asof = pd.concat(asof, ignore_index=True).drop_duplicates(["point", "nba_player_id", "game_id"])
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{season}_{label.replace(' ', '_')}{f'_limit{limit}' if limit else ''}"
    dec.to_csv(SAVE_DIR / f"decisions_{tag}.csv", index=False)       # git-ignored (data/); kept if a later step fails
    asof.to_parquet(SAVE_DIR / f"asof_{tag}.parquet", index=False)
    print(f"decisions saved to {(SAVE_DIR / f'decisions_{tag}.csv').relative_to(config.ROOT)}")
    table = score_table(dec, boot, seed)
    seg = segments(dec)
    rel = reliability(dec)
    g = gate(dec, boot, seed)
    stale = staleness(own_rows, own, asof, stale_boot) if not limit else pd.DataFrame()
    calls = {"calls": int(dec["calls"].sum()), "changed": int(dec["changed"].sum()), "fallback_rows": fallback}
    print(table.round(4).to_string(index=False))
    print(seg.round(4).to_string(index=False))
    print(f"gate: mean category Brier v1 - v0 = {g['diff']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}] (upper <= "
          f"{g['cat_margin']:+.3f}); P(win week) Brier v1 - v0 = {g['week_diff']:+.4f} (<= {g['week_guard']:+.2f}): "
          f"{'pass' if g['passes'] else 'fail'}")
    print(f"start/sit calls on decision days: {calls['changed']} of {calls['calls']} changed")
    if len(stale):
        print(stale.round(4).to_string(index=False))
    out = {"decisions": dec, "table": table, "segments": seg, "reliability": rel, "gate": g, "staleness": stale,
           "calls": calls, "model_uri": uri, "model_label": label, "model_run_id": model_run, "run_id": None}
    if log:
        out["run_id"] = log_run(out, season, sims, seed, boot, stale_boot, limit, path, bar, league, final_version)
    return out


def final(version: int, features_dir=F.OUT_DIR, guard=None, runner=None) -> dict:
    """Step B, pre-registered: the test-season backtest of registered fbb-projection `version` at the fixed sims,
    seed and bootstrap reps, then gate(). Same guard as `fbb.ml.models final-test` (pyfunc.finalist_guard: clean
    tree, model logged from HEAD, no finished step-B run of this version in `backtests` yet). `guard` and `runner`
    are for tests."""
    from fbb.ml import pyfunc as P

    (guard or P.finalist_guard)(version, EXPERIMENT)       # before any test-season row is read
    out = (runner or run)(P.test_season(), version, None, SIMS, SEED, BOOT, STALE_BOOT, None, log=True,
                          features_dir=features_dir, final_version=version)
    g = out["gate"]
    print(f"step B, {P.MODEL_NAME} v{version}: category gate {'PASS' if g['passes'] else 'FAIL'}")
    return out


def log_run(out: dict, season, sims, seed, boot, stale_boot, limit, path, bar, league,
            final_version: int | None = None) -> str:
    import mlflow

    from fbb.ml import pyfunc as P
    from fbb.ml import tracking

    dec = out["decisions"]
    sha = F.file_sha256(path)
    cutoff = league.date(int(league.days["scoring_period"].max())).date().isoformat()
    name = f"backtest {season}: {out['model_label']} vs v0 (as-of-D rows)"
    tags = {"model_uri": out["model_uri"], "season": str(season), "model_run_id": out["model_run_id"],
            "test_season_read": "yes" if F.SPLITS.get(season) == "test" else "no",
            **({P.FINAL_TAG: str(final_version)} if final_version is not None else {})}
    with tracking.start_run(EXPERIMENT, run_name=name, data_cutoff=cutoff, feature_version=F.FEATURE_VERSION,
                            tags=tags) as run:
        mlflow.log_params({"season": season, "model_name": P.MODEL_NAME, "model_uri": out["model_uri"],
                           "model_run_id": out["model_run_id"], "features": path.name, "parquet_sha256": sha,
                           "features_run_id": P.features_run_id(sha), "sims": sims, "seed": seed, "boot": boot,
                           "stale_boot": stale_boot, "limit": limit or "none", "cat_margin": CAT_MARGIN,
                           "week_guard": WEEK_GUARD,
                           "gate": "upper 95% bound of mean category Brier v1 - v0 <= cat_margin, and P(win week) "
                                   "Brier v1 - v0 <= week_guard",
                           "decision_points": "start = first scoring period; mid = first + len // 2",
                           "inputs": "as-of-D build (asof_build + game_rows): box scores before D, placeholder game "
                                     "on D, schedule columns per game, opp_* = opponent's as-of-D profile",
                           "team_asof": "last box-score team before D (this season, else last season)",
                           "matchups": dec["matchup_id"].nunique(), "decisions": len(dec),
                           **{f"v0.{k}": v for k, v in bar.params().items()}, "v0.pick": str(bar.pick)})
        m = {}
        for r in out["table"].itertuples():
            for k in ("v0", "v1", "diff", "lo", "hi"):
                m[f"{r.target}.{r.loss}.{k}"] = getattr(r, k)
        for r in out["segments"].itertuples():
            m.update({f"segment.{r.segment}.week.brier.{k}": getattr(r, k) for k in ("v0", "v1", "diff")})
        for r in out["staleness"].itertuples():
            key = r.comparison.replace(",", "").replace(" ", "_").replace("-", "_")
            m.update({f"stale.{r.point}.{key}.{k}": getattr(r, k) for k in ("score", "lo", "hi")})
        m.update({"calls": out["calls"]["calls"], "calls_changed": out["calls"]["changed"],
                  "fallback_rows": out["calls"]["fallback_rows"],
                  **{f"gate.{k}": float(out["gate"][k]) for k in ("cat_v0", "cat_v1", "diff", "lo", "hi",
                                                                   "week_diff", "passes")}, "no_row_players": float(dec["no_row"].sum())})
        mlflow.log_metrics({k: float(v) for k, v in m.items() if pd.notna(v)})
        mlflow.log_text(dec.to_csv(index=False), "backtest/decisions.csv")
        mlflow.log_text(out["table"].to_csv(index=False), "backtest/scores.csv")
        mlflow.log_text(out["segments"].to_csv(index=False), "backtest/segments.csv")
        mlflow.log_text(out["reliability"].to_csv(index=False), "backtest/reliability.csv")
        mlflow.log_figure(reliability_figure(out["reliability"], f"{season}: P(home wins), v0 vs {out['model_label']}"),
                          "backtest/reliability.png")
        if len(out["staleness"]):
            mlflow.log_text(out["staleness"].to_csv(index=False), "backtest/staleness.csv")
    print(f"MLflow run {run.info.run_id} (experiment {EXPERIMENT})")
    return run.info.run_id


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--season", type=int, default=None, help="season to backtest (not with --final)")
    p.add_argument("--final", action="store_true",
                   help="step B: the test season, once per finalist, at the pre-registered sims / seed / boot "
                        "(needs --version, a clean tree and a model logged from HEAD; no other options)")
    p.add_argument("--version", type=int, default=None, help="fbb-projection version (default: latest)")
    p.add_argument("--model-uri", default=None, help="a logged model instead: runs:/<run id>/model")
    p.add_argument("--sims", type=int, default=SIMS)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--boot", type=int, default=BOOT, help="bootstrap resamples over matchups")
    p.add_argument("--stale-boot", type=int, default=STALE_BOOT, help="bootstrap resamples for the staleness compare")
    p.add_argument("--limit", type=int, default=None, help="first N matchups only (no staleness), for a quick look")
    p.add_argument("--no-log", action="store_true", help="don't log to MLflow")
    a = p.parse_args(argv)
    if a.final:
        fixed = {"sims": SIMS, "seed": SEED, "boot": BOOT, "stale_boot": STALE_BOOT, "limit": None,
                 "no_log": False, "model_uri": None, "season": None}
        changed = [k for k, v in fixed.items() if getattr(a, k) != v]
        if changed or a.version is None:
            p.error("--final takes --version only (pre-registered settings); not: "
                    + ", ".join(f"--{k.replace('_', '-')}" for k in changed or ["(missing --version)"]))
        final(a.version)
        return
    if a.season is None:
        p.error("--season is required (or --final --version N for step B)")
    run(a.season, a.version, a.model_uri, a.sims, a.seed, a.boot, a.stale_boot, a.limit, log=not a.no_log)


if __name__ == "__main__":
    main()
