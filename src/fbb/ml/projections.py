"""Read the served projections (ml.player_projections, written by fbb.ml.score) for the lineup tools.

    from fbb.ml import projections
    proj, note = projections.load()            # None + the reason when missing, empty or stale
    row = proj.get(espn_player_id, day)        # that day's game, else his next projected game; None if none left
    today, later = projections.p_play_days(row["p_play"], tag, PLAY_PROB, 1.0, minutes=row["minutes"])

No mlflow import: analysis/lineup.py and daily_lineup.py read the table, never the model. Rows are mapped to ESPN
ids through ref.player_xwalk. The newest non-v0 model_version is served; a table older than MAX_AGE_HOURS is stale
and the tools fall back to their ESPN blend (as they do for a player without rows).

P(plays) and the injury tag (combine_p_play): the model never sees ESPN's tag, so its P(plays) averages over every
tag. The tools read the tag live, and a tag says more about today's game than about later ones, so each player gets
two values: one for a game today (the ET date the tool runs) and one for any later game. ACTIVE (or no tag) goes
through a logistic calibration on the model's logit P(plays) and projected minutes, with a same-day term
(ACTIVE_COEF): a starter the model has at 0.95 played 98% on the tag's day and 91% three or more days later, and a
rotation player the model has low after injuries plays far more often than a deep-bench player at the same P. OUT is
0 today and OUT_LATER_COEF on later days (some return within the week). DAY_TO_DAY and the other tags take the smaller
of the model's P(plays) and the tag's chance; SUSPENSION and INJURY_RESERVE are 0. fbb.ml.tag_calibration refits the
coefficients from the tag history (raw.espn_injury_daily).
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

TABLE = "ml.player_projections"
MAX_AGE_HOURS = 36
STATS = ["pts", "reb", "ast", "stl", "blk", "tov", "fg3m", "fgm", "fga", "ftm", "fta"]
FULL_PLAY = ("ACTIVE", "NORMAL")      # healthy tags (no tag counts as ACTIVE): the calibrated ACTIVE mapping

# P(plays) given the model and the tag, fit 2026-12-22 by fbb.ml.tag_calibration on the 2027 snapshot days 11-16,
# 11-18, 12-17, 12-19 and 12-21 (first capture before tip-off): fbb-projection v3's rows as of each day for its next
# 7 days of games (11-16 to 12-21), played = minutes > 0. n = 3,198 ACTIVE rows (690 on the tag's day), 330 OUT rows
# on later days. Out-of-fold log loss, one game date held out at a time, on the 3,426 ACTIVE and DAY_TO_DAY rows:
# 0.3570 vs 0.3632 for the old rule (the model's P as is), 15+ projected minutes 0.2896 vs 0.2941, same day 15+ minutes
# 0.1607 vs 0.1778; better on 4 of 5 snapshot days. OUT on later days: Brier 0.125 vs 0.146 for 0, better on 3 of 4
# snapshot days (log loss on all 4). MLflow experiment availability: fit run 8586a4226211420e81a619119055bdb5 and study
# run ea188f75edb14f77a8e4f89a1262718a, whose logged scores held out snapshot days instead (a little optimistic).
P_CLIP = 1e-4             # the model's P(plays) is clipped to [P_CLIP, 1 - P_CLIP] before its logit
MINUTES_CAP = 40.0        # projected minutes (given he plays) are capped here, then divided by 10
ACTIVE_TERMS = ("const", "logit_p", "minutes", "logit_p_x_minutes", "same_day")
ACTIVE_COEF = {"const": -1.343, "logit_p": 1.306, "minutes": 0.823, "logit_p_x_minutes": -0.267, "same_day": 0.688}
OUT_TERMS = ("const", "logit_p")
OUT_LATER_COEF = {"const": -1.410, "logit_p": 0.314}      # OUT tag, a game after the tag's day (today stays 0)


@dataclass
class Projections:
    rows: pd.DataFrame        # espn_player_id, game_date, p_play, minutes, STATS, ...
    version: str
    scored_at: pd.Timestamp

    def __post_init__(self):
        self.rows = self.rows.assign(game_date=pd.to_datetime(self.rows["game_date"]).dt.date)
        self._by = {int(k): g.sort_values("game_date") for k, g in self.rows.groupby("espn_player_id")}

    def get(self, espn_player_id, day: dt.date | None = None) -> dict | None:
        """The row of his game on `day`, else of his next projected game after it (day None: his first row). None
        when he has no row on or after the day (past his last projected game): the caller falls back for him,
        never to an old game's row."""
        g = self._by.get(int(espn_player_id))
        if g is None or g.empty:
            return None
        later = g if day is None else g[g["game_date"] >= day]
        return later.iloc[0].to_dict() if len(later) else None

    @property
    def label(self) -> str:
        return f"fbb-projection v{self.version} (scored {self.scored_at:%Y-%m-%d %H:%M} UTC)"


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), P_CLIP, 1 - P_CLIP)
    return np.log(p / (1 - p))


def active_terms(p, minutes, same_day) -> np.ndarray:
    """Inputs of the ACTIVE mapping, [..., len(ACTIVE_TERMS)] in that order (fbb.ml.tag_calibration fits on them)."""
    lp = _logit(p)
    m = np.clip(np.asarray(minutes, dtype=float), 0, MINUTES_CAP) / 10
    lp, m, s = np.broadcast_arrays(lp, m, np.asarray(same_day, dtype=float))
    return np.stack([np.ones_like(lp), lp, m, lp * m, s], axis=-1)


def out_terms(p) -> np.ndarray:
    """Inputs of the later-day OUT mapping, [..., len(OUT_TERMS)] in that order."""
    lp = _logit(p)
    return np.stack([np.ones_like(lp), lp], axis=-1)


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _finite(x) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):            # pd.NA, a string
        return False


def p_active(p, minutes, same_day, coef: dict = ACTIVE_COEF):
    """P(plays) of an ACTIVE player: the model's p, his projected minutes (given he plays), and whether the game is on
    the tag's day. Monotone in p over the minutes cap (logit_p + MINUTES_CAP / 10 * logit_p_x_minutes > 0)."""
    return _sigmoid(active_terms(p, minutes, same_day) @ np.array([coef[k] for k in ACTIVE_TERMS]))


def p_out_later(p, coef: dict = OUT_LATER_COEF):
    """P(plays) of a player tagged OUT, for a game after the tag's day (on the tag's day it is 0)."""
    return _sigmoid(out_terms(p) @ np.array([coef[k] for k in OUT_TERMS]))


def combine_p_play(model_p: float, status: str | None, status_probs: dict, default: float, *, minutes,
                   same_day: bool) -> float:
    """P(plays) of one game from the model's P(plays) and the ESPN injury tag read today. same_day: the game is today
    (the ET date the tool runs), when the tag says the most. ACTIVE / NORMAL / no tag: p_active (the model's p as is
    when the row has no minutes); OUT: 0 today, p_out_later on a later day; another tag worth 0 in status_probs
    (SUSPENSION, INJURY_RESERVE): 0; any other tag (DAY_TO_DAY, ...): the smaller of the model's p and the tag's
    chance (a tag not in status_probs gets `default`)."""
    status = status or "ACTIVE"
    if status in FULL_PLAY:
        if not _finite(minutes):
            return float(model_p)
        return float(p_active(model_p, minutes, same_day))
    if status == "OUT":
        return 0.0 if same_day else float(p_out_later(model_p))
    s = status_probs.get(status, default)
    if s <= 0:
        return 0.0
    return float(min(model_p, s))


def p_play_days(model_p: float, status: str | None, status_probs: dict, default: float, *, minutes) -> tuple:
    """(P(plays) of a game today, of a later game): combine_p_play on and after the tag's day."""
    return tuple(combine_p_play(model_p, status, status_probs, default, minutes=minutes, same_day=s)
                 for s in (True, False))


def load(now: dt.datetime | None = None, read=None, max_age_hours: float = MAX_AGE_HOURS):
    """(Projections, note) for the newest served model, or (None, reason) when the table can't be read, is empty
    or is older than max_age_hours. `read` (sql -> DataFrame) is for tests."""
    if read is None:
        from fbb.db import read_sql as read
    now = pd.Timestamp(now or dt.datetime.now(dt.timezone.utc))
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    try:
        latest = read(f"SELECT model_version, max(scored_at) AS scored_at FROM {TABLE} "
                      "WHERE model_version <> 'v0' GROUP BY model_version ORDER BY 2 DESC LIMIT 1")
    except Exception as e:                                   # no table yet, no database, no network
        return None, f"{TABLE} unavailable ({type(e).__name__})"
    if latest.empty:
        return None, f"{TABLE} is empty"
    version = str(latest["model_version"].iloc[0])
    scored = pd.Timestamp(latest["scored_at"].iloc[0])
    scored = scored.tz_localize("UTC") if scored.tzinfo is None else scored.tz_convert("UTC")
    age = (now - scored).total_seconds() / 3600
    if age > max_age_hours:
        return None, f"{TABLE} is stale (scored {age:.0f} h ago, limit {max_age_hours:.0f} h)"
    since = (now.tz_convert("America/New_York").date() - dt.timedelta(days=1)).isoformat()
    try:
        rows = read(f"""
            SELECT x.espn_player_id, p.nba_player_id, p.player_name, p.game_date, p.team, p.opponent, p.p_play,
                   p.minutes, {', '.join('p.' + s for s in STATS)}
            FROM {TABLE} p JOIN ref.player_xwalk x ON x.nba_player_id = p.nba_player_id
            WHERE p.model_version = '{version.replace("'", "")}' AND p.game_date >= '{since}'""")
    except Exception as e:                                   # the connection dropped between the two reads
        return None, f"{TABLE} rows unavailable ({type(e).__name__})"
    if rows.empty:
        return None, f"{TABLE} has no rows from {since} on for v{version}"
    proj = Projections(rows, version, scored)
    return proj, proj.label
