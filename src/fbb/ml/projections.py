"""Read the served projections (ml.player_projections, written by fbb.ml.score) for the lineup tools.

    from fbb.ml import projections
    proj, note = projections.load()            # None + the reason when missing, empty or stale
    row = proj.get(espn_player_id, day)        # that day's game, else his next projected game; None if none left

No mlflow import: analysis/lineup.py and daily_lineup.py read the table, never the model. Rows are mapped to ESPN
ids through ref.player_xwalk. The newest non-v0 model_version is served; a table older than MAX_AGE_HOURS is stale
and the tools fall back to their ESPN blend (as they do for a player without rows).
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import pandas as pd

TABLE = "ml.player_projections"
MAX_AGE_HOURS = 36
STATS = ["pts", "reb", "ast", "stl", "blk", "tov", "fg3m", "fgm", "fga", "ftm", "fta"]
FULL_PLAY = ("ACTIVE", "NORMAL")      # injury tags under which the model's P(plays) is used as is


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


def combine_p_play(model_p: float, status: str, status_probs: dict, default: float) -> float:
    """P(plays) from the model and the ESPN injury tag: a tag worth 0 (OUT, suspended) stays 0; ACTIVE / NORMAL
    take the model's value; any other tag (day-to-day, questionable) takes the smaller of the two."""
    s = status_probs.get(status, default)
    if s <= 0:
        return 0.0
    return float(model_p) if status in FULL_PLAY else float(min(model_p, s))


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
