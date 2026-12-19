"""Training data for the projection models: one row per player x team game, as known before tip-off.

    python -m fbb.ml.features              # build, save data/ml/features_v<N>.parquet, log it to MLflow
    python -m fbb.ml.features --no-log     # build and save only

Rows (stints): a stint is a run of consecutive appearances for one team in a season (a player traded away
and back has two stints with that team). His rows are every game that team played from the stint's first
to its last appearance, so games he sat in between are rows too (played = 0): an availability model learns
from them. Two extensions put back absences that don't end in a return, which the logs alone would hide:
- tail: a player's last stint of the season runs to his team's last game when he was a rotation player
  going in (>= ROTATION_MIN minutes over his last 10 appearances): season-ending and current injuries.
- head: his first stint starts at his team's first game when he ended last season with the same team as a
  rotation player: injured on opening night.
Rows added by an extension have `extended` = 1. `head_eligible` = 1 marks the stints the head rule applied to (his
first stint, same team as he ended last season, rotation then): their first row exists whether or not he played it.
What stays biased: non-rotation players' tails (waived or benched for good can't be told apart), and the first row
of any other stint (`stint_game_no` = 1, `head_eligible` = 0: a debut, a new signing, the first game after a trade),
which is a game played by construction. Train P(plays) without those (fbb.ml.evaluate.p_play_rows).

Features: FEATURES below lists every column by group, with the reason it's there. Every feature uses only
games before the row's game. Through v5/v6 the `teammates_out` group read the game's own box score (teammates
sitting tonight, SAME_DAY_FEATURES); v7 replaced it with the lagged version (teammates who sat his team's previous
game), so SAME_DAY_FEATURES is empty. tests/test_ml_features.py changes a game's box score and asserts that no
feature moves for that game or any earlier one. Windows of "last N games" count the player's games played,
stay inside one season, and are empty (NaN) until he has played one; the models handle NaN, and `prior_*`
columns (last season) carry the early-season signal.

Make% inputs (MAKE_INPUTS, v6): this season's makes and attempts before the game and last season's totals, for
the beta-binomial make% in fbb.ml.models. They are as-of columns like the features, but not tree features: the
models read them by name. Built here, from the whole history, so a frame of a few rows (serving) carries them.

Labels: played, minutes and the box score (FG% and FT% as makes and attempts). A game he missed, or logged
0 minutes in, is played = 0 with a zero box score.

Sources: core.player_games (stats.nba.com logs; the schedule is rebuilt from them, so ids and team codes
never cross between ESPN and NBA), data/nba_player_seasons.csv: last season's per-game line and this
season's age (no current-season stats are read from it), and raw.espn_players: each season's ESPN position
(by espn_player_id). Train/serve difference: every past season's pool was fetched on 2026-11-13, so its position is
ESPN's end-of-period label for that season, read back after the fact; the current season's pool is replaced by every
load (fbb.ingest), so its rows carry the in-season position as of the latest load, which is what serving reads (all of
a player's current-season rows move together if ESPN reclassifies him). load_positions returns each season's
fetched_at, and build raises when a season in the frame has no pool at all (it would otherwise take every player's
label from another season without a sign of it).
Conferences (for the `race` group) are the CONFERENCES table below, not data.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from fbb import config

FEATURE_VERSION = 7        # v7: teammates-out lagged to the team's previous game; head_eligible (meta) added
FIRST_SEASON = 2022                      # first season of NBA game logs in the database
SPLITS = {2022: "train", 2023: "train", 2024: "train", 2025: "valid", 2026: "test"}   # later seasons: "live"
AGES_CSV = config.ROOT / "data" / "nba_player_seasons.csv"
OUT_DIR = config.ROOT / "data" / "ml"

RATE_STATS = ["pts", "reb", "ast", "stl", "blk", "tov", "fg3m", "fga", "fta"]     # per-36 rates
BOX = ["minutes", "pts", "reb", "ast", "stl", "blk", "tov", "fg3m", "fgm", "fga", "ftm", "fta"]
LABELS = ["played"] + BOX
META = ["season", "split", "game_id", "game_date", "team", "opponent", "nba_player_id", "espn_player_id",
        "player_name", "stint_game_no", "extended", "head_eligible"]
EWM_HALFLIFE = 5          # games played; weight halves every 5 games back
FG_PRIOR_ATTEMPTS = 100   # shrink this season's FG% toward last season's as if it were worth 100 FGA
FT_PRIOR_ATTEMPTS = 40    # same for FT%
LEAGUE_FG, LEAGUE_FT = 0.47, 0.78   # last season's % is itself pulled toward these (and used without one)
LEAGUE_PRIOR_ATTEMPTS = 50          # weight of the league average in last season's %
ROTATION_MIN = 15         # minutes per game (recent) at or above this = a rotation player (v5; v4 used 10:
                          # owner 2026-12-17 took 15 by the Phase 3 ablation score, within noise)
FRESH_ABSENCE = 3         # a teammate's absence counts as "fresh" for his first 3 straight games out
RETURN_MIN_ABSENCE = 3    # missing this many team games in a row makes his next game a "return"
RETURN_WINDOW = 10        # games_since_return stops counting here ("long since back")
POSITIONS = {"PG": 1, "SG": 2, "SF": 3, "PF": 4, "C": 5}   # guard-to-big scale, so a tree can split it
SEASON_GAMES = 82         # regular-season games per team
PLAYIN_SPOTS = 10         # top 10 of a conference reach the play-in
DIRECT_SPOTS = 6          # top 6 go straight to the playoffs
CONFERENCES = {           # stats.nba.com team codes (core.player_games); a team not listed is an error
    **dict.fromkeys(["ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DET", "IND", "MIA", "MIL", "NYK", "ORL", "PHI",
                     "TOR", "WAS"], "East"),
    **dict.fromkeys(["DAL", "DEN", "GSW", "HOU", "LAC", "LAL", "MEM", "MIN", "NOP", "OKC", "PHX", "POR", "SAC",
                     "SAS", "UTA"], "West"),
}

_rates = {f"{s}_p36_{w}": f"{s.upper()} per 36 minutes, {d}"
          for s in RATE_STATS for w, d in (("l10", "last 10 games played"), ("szn", "this season so far"))}

FEATURES: dict[str, dict[str, str]] = {
    "availability": {
        "played_prev": "played his team's previous game (1/0); a fresh absence often continues",
        "missed_streak": "team games missed in a row going in; long streaks = injury, not rest",
        "played_share_l10": "share of his last 10 team games (in his stints) that he played",
        "played_share_szn": "share of his team games this season (in his stints) that he played",
        "days_since_played": "days since he last played this season",
        "games_played_szn": "games played this season so far; how much to trust the season averages",
    },
    "return": {
        "games_since_return": f"games played since he came back from his latest absence of {RETURN_MIN_ABSENCE}+ "
                              f"team games this season as a rotation player (0 = still out or tonight would be the first game back; "
                              f"capped at {RETURN_WINDOW}; blank = no such absence): minutes limits and rust",
        "return_absence_len": "how many games that absence lasted (while still out: the streak so far); a 20-game "
                              "injury ramps up slower than a 4-game one",
    },
    "minutes": {
        "min_last": "minutes in his last game played",
        "min_avg3": "average minutes, last 3 games played",
        "min_avg5": "average minutes, last 5 games played",
        "min_avg10": "average minutes, last 10 games played",
        "min_avg20": "average minutes, last 20 games played",
        "min_ewm": f"exponentially weighted minutes (half-life {EWM_HALFLIFE} games played)",
        "min_szn": "average minutes this season so far",
        "min_std10": "spread of minutes over the last 10 games played; a shaky role",
        "min_trend": "min_avg5 - min_avg20: role growing (+) or shrinking (-)",
    },
    "rates": _rates,
    "role": {
        "usage_l10": "usage share, last 10 games played: his (FGA + 0.44 FTA + TO) over his team's while he was on "
                     "the floor (NBA's USG%, as a fraction)",
        "usage_szn": "usage share this season so far",
        "position": "ESPN's default position that season, 1 = PG ... 5 = C",
    },
    "shooting": {
        "fg_pct_shrunk": f"this season's FG%, pulled toward last season's ({FG_PRIOR_ATTEMPTS} FGA of weight)",
        "ft_pct_shrunk": f"this season's FT%, pulled toward last season's ({FT_PRIOR_ATTEMPTS} FTA of weight)",
    },
    "prior_season": {
        "prior_gp": "games played last season (durability)",
        "prior_min": "minutes per game last season",
        **{f"prior_{s}_p36": f"{s.upper()} per 36 minutes last season" for s in RATE_STATS},
    },
    "schedule": {
        "is_home": "home game",
        "days_rest": "days since his team's previous game (1 = back-to-back)",
        "is_b2b": "second night of a back-to-back; stars get rested",
        "team_games_last7": "games his team played in the 7 days before; fatigue",
        "team_game_no": "his team's game number this season; late-season rest and tanking",
    },
    "teammates_out": {
        "out_min_prev": f"recent minutes (min_ewm) of rotation teammates who sat his team's previous game, out at "
                        f"most {FRESH_ABSENCE} straight games by then (longer absences are already in everyone's "
                        "minutes); a fresh absence often continues, so its minutes are still to redistribute (v7: "
                        "lagged from v6's same-day out_min_tonight, so it is known before tip-off)",
        "out_shots_prev": "the same teammates' shot volume per game (FGA + 0.44 FTA): usage to redistribute",
    },
    "team_context": {
        "team_win_pct": "his team's win share so far; bad teams sit veterans late in the season",
        "team_pace": "his team's possessions per 48 minutes so far",
    },
    "race": {
        "conf_rank": "his team's place in its conference by win share, from games before today (ties share a place)",
        "playin_margin": f"games ahead of (+) the {PLAYIN_SPOTS + 1}th-place team, or behind (-) the "
                         f"{PLAYIN_SPOTS}th, in its conference: how much the play-in race is still worth (places go "
                         "by win share, so a team inside with fewer games played can show a small minus)",
        "eliminated": f"1 = can't reach the top {PLAYIN_SPOTS} even by winning out ({PLAYIN_SPOTS} conference rivals "
                      "already have more wins; tiebreakers ignored): a player who sits on such a team tends to "
                      "stay out (shutdowns); healthy players don't sit more",
        "clinched_top6": f"1 = sure of a top-{DIRECT_SPOTS} place (at most {DIRECT_SPOTS - 1} rivals can still reach "
                         "its wins; tiebreakers ignored): stars rested before the playoffs",
    },
    "opponent": {
        "opp_pace": "opponent's possessions per 48 so far; more possessions = more stats for everyone",
        "opp_allowed_pts": "points per game the opponent allows",
        "opp_allowed_reb": "rebounds per game the opponent allows",
        "opp_allowed_ast": "assists per game the opponent allows",
        "opp_allowed_fg3m": "3-pointers per game the opponent allows",
        "opp_forced_tov": "turnovers per game the opponent forces (his TO)",
        "opp_own_tov": "turnovers per game the opponent commits (his steals)",
        "opp_own_fga": "shots per game the opponent takes (his blocks and rebounds)",
    },
    "player": {
        "age": "age this season (NBA's age for the season)",
    },
}
FEATURE_COLUMNS = [c for group in FEATURES.values() for c in group]
SAME_DAY_FEATURES: list[str] = []     # features reading the game's own box score: none since v7 (v5-v6: out_*_tonight)

# Inputs of the beta-binomial make% (fbb.ml.models.betabin_pct), as of before the game. Not tree features: the trees
# read FEATURE_COLUMNS, the make% prior reads these by name.
MAKE_BOX = ["fgm", "fga", "ftm", "fta"]
MAKE_INPUTS: dict[str, str] = {
    **{f"mk_szn_{c}": f"{c.upper()} this season before the game (sum over his earlier rows; games missed count 0)"
       for c in MAKE_BOX},
    **{f"mk_prev_{c}": f"{c.upper()} last season, total: his rows' box scores when that season is in the logs, else "
                       f"the player-season file's per-game line x GP (2022's last season); blank without one"
       for c in MAKE_BOX},
}
MAKE_INPUT_COLUMNS = list(MAKE_INPUTS)
INPUT_COLUMNS = FEATURE_COLUMNS + MAKE_INPUT_COLUMNS   # every as-of column a model reads


# ---------------------------------------------------------------------------------------------- loading

def load_player_games(first=FIRST_SEASON, last=None) -> pd.DataFrame:
    """Regular-season box scores from core.player_games."""
    from fbb.db import read_sql
    last = last or config.current_season()
    return read_sql(f"""
        SELECT season, game_id, game_date, nba_player_id, espn_player_id, player_name, team, opponent,
               is_home, result, minutes, pts, reb, oreb, ast, stl, blk, tov, fg3m, fgm, fga, ftm, fta
        FROM core.player_games
        WHERE season_type = 'Regular Season' AND season BETWEEN {int(first)} AND {int(last)}""")


def load_positions() -> pd.DataFrame:
    """ESPN's default position by ESPN player id and season, from each season's player pool, with the pool's
    fetched_at.

    The current season's pool is replaced by every load (fbb.ingest), so its positions are in-season, as of the latest
    load: the same values serving reads. Every past season was fetched on 2026-11-13, so past seasons carry ESPN's
    end-of-period (post-hoc) labels, not what ESPN showed during that season. A test that lagged positions one season
    moved the makes study by <3% of its gain (ml-reviewer, 2026-12-18)."""
    from fbb.db import read_sql
    return read_sql("""
        SELECT p.player_id AS espn_player_id, p.season, pos.slot_name AS position, p.fetched_at
        FROM raw.espn_players p
        JOIN ref.lineup_slots pos ON pos.slot_id = (p.payload #>> '{player,defaultPositionId}')::int - 1""")


def load_player_seasons(path=AGES_CSV) -> pd.DataFrame:
    """Age and per-game line by player x season (cached from stats.nba.com by analysis/trade_eval.py)."""
    return pd.read_csv(path)


# ---------------------------------------------------------------------------------------------- building

def build(pg: pd.DataFrame, player_seasons: pd.DataFrame, positions: pd.DataFrame | None = None,
          conferences: dict[str, str] | None = None, rotation_min: float | None = None,
          fresh_min: float | None = None) -> pd.DataFrame:
    """The feature table from box scores, the player-season file and positions (espn_player_id, position).
    Pure: no database, no network. Without positions, `position` is blank. `conferences` (team -> conference)
    defaults to CONFERENCES. `rotation_min` (default ROTATION_MIN) is the rotation cutoff for stint extensions,
    returns and teammates out; `fresh_min` (default: rotation_min) overrides it for teammates out only."""
    rotation_min = ROTATION_MIN if rotation_min is None else rotation_min
    fresh_min = rotation_min if fresh_min is None else fresh_min
    pg = pg.copy()
    pg["game_date"] = pd.to_datetime(pg["game_date"])
    pg["minutes"] = pd.to_numeric(pg["minutes"], errors="coerce").fillna(0.0)
    pg = pg.sort_values(["nba_player_id", "season", "game_date", "game_id"], kind="stable").reset_index(drop=True)
    tg = team_games(pg, conferences)
    df = expected_games(pg, tg, stints(pg, tg, rotation_min))
    df = add_team_totals(df, tg)
    df = add_player_history(df)
    df = add_return(df, rotation_min)
    df = add_team_context(df, tg, fresh_min)
    df = add_prior_season(df, player_seasons, pg)
    df = add_make_history(df, player_seasons)
    df = add_position(df, positions)
    df["split"] = df["season"].map(SPLITS).fillna("live")
    return df[META + INPUT_COLUMNS + LABELS].reset_index(drop=True)


def _by(df, keys):
    return [df[k] for k in keys]


def _prior_mean(s: pd.Series, by) -> pd.Series:
    """Mean of the earlier values in each group (NaN for the first)."""
    prev = s.groupby(by, sort=False).shift(1)
    total = prev.fillna(0).groupby(by, sort=False).cumsum()
    count = prev.notna().astype(float).groupby(by, sort=False).cumsum()
    return total / count.where(count > 0)


def team_games(pg: pd.DataFrame, conferences: dict[str, str] | None = None) -> pd.DataFrame:
    """One row per team x game with box-score totals, the opponent's totals and as-of-tip-off team features."""
    sums = ["minutes", "pts", "reb", "oreb", "ast", "stl", "blk", "tov", "fg3m", "fga", "fta"]
    tg = (pg.groupby(["season", "game_id", "team"], as_index=False)
            .agg(game_date=("game_date", "first"), opponent=("opponent", "first"), is_home=("is_home", "first"),
                 result=("result", "first"), **{c: (c, "sum") for c in sums}))
    tg["poss"] = tg["fga"] - tg["oreb"] + tg["tov"] + 0.44 * tg["fta"]
    opp = tg[["game_id", "team"] + sums + ["poss"]].rename(
        columns={"team": "opponent", **{c: f"o_{c}" for c in sums + ["poss"]}})
    tg = tg.merge(opp, on=["game_id", "opponent"], how="left")
    # possessions per 48 minutes of team play (team minutes are 5 x game minutes, so 240 per 48)
    tg["pace"] = (tg["poss"] + tg["o_poss"]) / 2 * 240 / tg["minutes"].where(tg["minutes"] > 0)
    tg["win"] = (tg["result"] == "W").astype(float)

    tg = tg.sort_values(["team", "season", "game_date", "game_id"], kind="stable").reset_index(drop=True)
    by = _by(tg, ["team", "season"])
    tg["team_game_no"] = tg.groupby(["team", "season"], sort=False).cumcount() + 1
    tg["days_rest"] = (tg["game_date"] - tg["game_date"].groupby(by, sort=False).shift(1)).dt.days
    tg["is_b2b"] = (tg["days_rest"] == 1).astype(float)
    tg["team_games_last7"] = _count_in_window(tg, days=7)
    tg["team_win_pct"] = _prior_mean(tg["win"], by)
    tg["team_pace"] = _prior_mean(tg["pace"], by)
    asof = {"allowed_pts": "o_pts", "allowed_reb": "o_reb", "allowed_ast": "o_ast", "allowed_fg3m": "o_fg3m",
            "forced_tov": "o_tov", "own_tov": "tov", "own_fga": "fga"}
    for name, col in asof.items():
        tg[f"_{name}"] = _prior_mean(tg[col], by)
    # the opponent's as-of numbers for this game come from the opponent's own row of the same game
    o = tg[["game_id", "team", "team_pace"] + [f"_{n}" for n in asof]].rename(
        columns={"team": "opponent", "team_pace": "opp_pace", **{f"_{n}": f"opp_{n}" for n in asof}})
    tg = tg.merge(o, on=["game_id", "opponent"], how="left")
    tg = tg.merge(race(tg, conferences), on=["season", "team", "game_date"], how="left")
    return tg.drop(columns=[f"_{n}" for n in asof])


def race(tg: pd.DataFrame, conferences: dict[str, str] | None = None) -> pd.DataFrame:
    """Conference standings going into each team game day (games on earlier dates only), as race features.
    One row per season x team x date the team played. A team missing from `conferences` (default CONFERENCES)
    raises: lumped into a made-up conference its flags would be wrong without any sign of it."""
    conferences = CONFERENCES if conferences is None else conferences
    unknown = sorted(set(tg["team"]) - set(conferences))
    if unknown:
        raise ValueError(f"teams with no conference: {unknown}; add them to features.CONFERENCES")
    out = []
    for season, s in tg.groupby("season", sort=True):
        teams = sorted(s["team"].unique())
        dates = pd.DatetimeIndex(np.sort(s["game_date"].unique()))
        wins = np.zeros((len(teams), len(dates)))
        games = np.zeros((len(teams), len(dates)))
        for i, team in enumerate(teams):
            g = s[s["team"] == team].sort_values("game_date", kind="stable")
            k = np.searchsorted(g["game_date"].to_numpy(), dates.to_numpy(), side="left")   # games before each date
            wins[i] = np.r_[0.0, g["win"].cumsum().to_numpy()][k]
            games[i] = k
        played = {(t, d) for t, d in zip(s["team"], s["game_date"])}
        conf = np.array([conferences[t] for t in teams])
        for j, date in enumerate(dates):
            for c in np.unique(conf):
                idx = np.flatnonzero(conf == c)
                w, n = wins[idx, j], games[idx, j]
                lost, left = n - w, SEASON_GAMES - n
                pct = np.where(n > 0, w / np.maximum(n, 1), np.nan)
                rank = pd.Series(pct).rank(method="min", ascending=False).to_numpy()
                # standings order: win share, then wins minus losses; teams without a game last
                order = np.lexsort((-(w - lost), -np.nan_to_num(pct, nan=-1.0)))
                pos = np.empty(len(idx), dtype=int)
                pos[order] = np.arange(len(idx))
                margin = np.full(len(idx), np.nan)
                if len(idx) > PLAYIN_SPOTS:
                    last_in, first_out = order[PLAYIN_SPOTS - 1], order[PLAYIN_SPOTS]
                    inside = pos < PLAYIN_SPOTS
                    margin = np.where(inside,
                                      ((w - w[first_out]) + (lost[first_out] - lost)) / 2,
                                      -((w[last_in] - w) + (lost - lost[last_in])) / 2)
                    margin = np.where(n > 0, margin, np.nan)
                for a, i in enumerate(idx):
                    if (teams[i], date) not in played:
                        continue
                    rivals = np.arange(len(idx)) != a
                    out.append({
                        "season": season, "team": teams[i], "game_date": date, "conf_rank": rank[a],
                        "playin_margin": margin[a],
                        "eliminated": float((w[rivals] > w[a] + left[a]).sum() >= PLAYIN_SPOTS),
                        "clinched_top6": float((w[rivals] + left[rivals] >= w[a]).sum() <= DIRECT_SPOTS - 1),
                    })
    cols = ["season", "team", "game_date", "conf_rank", "playin_margin", "eliminated", "clinched_top6"]
    return pd.DataFrame(out, columns=cols)


def _count_in_window(tg: pd.DataFrame, days: int) -> pd.Series:
    """Games the same team played in the `days` days before each game (same season)."""
    out = pd.Series(0, index=tg.index, dtype=float)
    for _, idx in tg.groupby(["team", "season"], sort=False).groups.items():
        d = tg.loc[idx, "game_date"].to_numpy()
        lo = np.searchsorted(d, d - np.timedelta64(days, "D"), side="left")
        out.loc[idx] = np.arange(len(d)) - lo
    return out


def stints(pg: pd.DataFrame, tg: pd.DataFrame, rotation_min: float | None = None) -> pd.DataFrame:
    """One row per stint (consecutive appearances for one team) with the date range its rows cover."""
    rotation_min = ROTATION_MIN if rotation_min is None else rotation_min
    keys = ["nba_player_id", "season"]
    a = pg[keys + ["team", "game_date", "minutes"]].copy()             # pg is sorted by player, season, date
    a["run"] = (a["team"] != a.groupby(keys, sort=False)["team"].shift(1)).astype(int).groupby(_by(a, keys)).cumsum()
    st = (a.groupby(keys + ["run", "team"], as_index=False, sort=False)
            .agg(first=("game_date", "min"), last=("game_date", "max")))
    # rotation going into the stint's end: average minutes over its last 10 appearances with minutes
    on = a[a["minutes"] > 0].copy()
    on["from_end"] = on.groupby(keys + ["run"], sort=False).cumcount(ascending=False)
    tail = on[on["from_end"] < 10].groupby(keys + ["run"])["minutes"].mean().rename("tail_min")
    st = st.merge(tail.reset_index(), on=keys + ["run"], how="left")
    st["is_last"] = st["run"] == st.groupby(keys)["run"].transform("max")
    span = tg.groupby(["season", "team"])["game_date"].agg(team_first="min", team_last="max").reset_index()
    st = st.merge(span, on=["season", "team"], how="left")
    rotation = st["tail_min"] >= rotation_min
    st["start"], st["end"] = st["first"], st["last"]
    st.loc[st["is_last"] & rotation, "end"] = st["team_last"]
    # head: ended last season with this team as a rotation player
    prev = st[st["is_last"]][["nba_player_id", "season", "team", "tail_min"]].rename(
        columns={"team": "prev_team", "tail_min": "prev_tail_min"})
    prev["season"] = prev["season"] + 1
    st = st.merge(prev, on=keys, how="left")
    head = (st["run"] == 1) & (st["prev_team"] == st["team"]) & (st["prev_tail_min"] >= rotation_min)
    st.loc[head, "start"] = st["team_first"]
    st["head_eligible"] = head.astype(float)
    return st[keys + ["run", "team", "first", "last", "start", "end", "head_eligible"]]


def expected_games(pg: pd.DataFrame, tg: pd.DataFrame, st: pd.DataFrame) -> pd.DataFrame:
    """Every team game inside each stint, with his box score (zeros if he sat or logged 0 minutes)."""
    cols = ["season", "game_id", "team", "game_date", "opponent", "is_home"]
    df = st.merge(tg[cols], on=["season", "team"])
    df = df[(df["game_date"] >= df["start"]) & (df["game_date"] <= df["end"])]
    df["extended"] = ((df["game_date"] < df["first"]) | (df["game_date"] > df["last"])).astype(float)
    df = df.merge(pg[["game_id", "nba_player_id", "espn_player_id", "player_name"] + BOX],
                  on=["game_id", "nba_player_id"], how="left")
    df[BOX] = df[BOX].fillna(0.0).astype(float)
    df["played"] = (df["minutes"] > 0).astype(float)
    df.loc[df["played"] == 0, BOX] = 0.0
    # name and ESPN id for the games he sat, from his latest row
    who = pg.drop_duplicates("nba_player_id", keep="last").set_index("nba_player_id")   # pg is sorted by date
    df["player_name"] = df["player_name"].fillna(df["nba_player_id"].map(who["player_name"]))
    df["espn_player_id"] = df["espn_player_id"].fillna(df["nba_player_id"].map(who["espn_player_id"]))
    df = df.sort_values(["nba_player_id", "season", "game_date", "game_id"], kind="stable").reset_index(drop=True)
    df["stint_game_no"] = df.groupby(["nba_player_id", "season", "run"], sort=False).cumcount() + 1
    return df.drop(columns=["run", "first", "last", "start", "end"])


def add_team_totals(df: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    """His team's usage plays (FGA + 0.44 FTA + TO) and player-minutes in each game, for usage share."""
    t = tg[["game_id", "team"]].assign(_tm_use=tg["fga"] + 0.44 * tg["fta"] + tg["tov"], _tm_min=tg["minutes"])
    return df.merge(t, on=["game_id", "team"], how="left")


def _asof(df: pd.DataFrame, post, keys):
    """State after each player's most recent game played *before* this row.

    `post` (Series or DataFrame) holds the state right after a played game and NaN on other rows. Shift one
    row, then carry forward inside the player-season: a row only ever sees games strictly before it.
    A played game whose own value is NaN (min_std10 after one game) also carries the older value forward;
    no column has an older value in that case.
    """
    by = _by(df, keys)
    return post.groupby(by, sort=False).shift(1).groupby(by, sort=False).ffill()


def add_player_history(df: pd.DataFrame) -> pd.DataFrame:
    """Availability, minutes, per-36 rates and running shooting totals, as of before each game."""
    keys = ["nba_player_id", "season"]
    df = df.copy()
    by = _by(df, keys)

    # availability, over the team games in his stints
    prev = df["played"].groupby(by, sort=False).shift(1)
    n = df.groupby(keys, sort=False).cumcount()                       # team games before this one
    cum = prev.fillna(0).groupby(by, sort=False).cumsum()             # of those, games played
    df["played_prev"] = prev
    df["games_played_szn"] = cum
    df["played_share_szn"] = cum / n.where(n > 0)
    df["played_share_l10"] = (cum - cum.groupby(by, sort=False).shift(10).fillna(0)) / n.clip(upper=10).where(n > 0)
    last_rowno = (n + 1).where(df["played"] == 1).groupby(by, sort=False).shift(1).groupby(by, sort=False).ffill()
    df["missed_streak"] = n - last_rowno.fillna(0)
    df["days_since_played"] = (df["game_date"] - _asof(df, df["game_date"].where(df["played"] == 1), keys)).dt.days

    # minutes and per-36 rates over games played: computed on the played rows, then carried to every row
    p = df[df["played"] == 1]
    pby = _by(p, keys)
    gp = p.groupby(keys, sort=False)
    k = gp.cumcount() + 1                                             # games played, this one included

    def csum(s):
        return s.groupby(pby, sort=False).cumsum()

    def rsum(s, w):                                                   # sum of the last w games played
        c = csum(s)
        return c - c.groupby(pby, sort=False).shift(w).fillna(0)

    def ewm(col):
        return gp[col].ewm(halflife=EWM_HALFLIFE).mean().droplevel([0, 1])

    post = pd.DataFrame(index=p.index)
    m = p["minutes"]
    post["min_last"] = m
    for w in (3, 5, 10, 20):
        post[f"min_avg{w}"] = rsum(m, w) / k.clip(upper=w)
    post["min_ewm"] = ewm("minutes")
    post["min_szn"] = csum(m) / k
    post["min_std10"] = gp["minutes"].rolling(10, min_periods=2).std().droplevel([0, 1])
    min10, minszn = rsum(m, 10), csum(m)
    for s in RATE_STATS:
        post[f"{s}_p36_l10"] = rsum(p[s], 10) / min10 * 36
        post[f"{s}_p36_szn"] = csum(p[s]) / minszn * 36
    for s in ("fgm", "fga", "ftm", "fta"):
        post[f"_{s}"] = csum(p[s])
    post["_shots_ewm"] = ewm("fga") + 0.44 * ewm("fta")
    # usage share: his plays over the team's plays during his minutes (team minutes / 5 = game length)
    use = p["fga"] + 0.44 * p["fta"] + p["tov"]
    floor = p["minutes"] * p["_tm_use"] / (p["_tm_min"] / 5).where(p["_tm_min"] > 0)
    post["usage_l10"] = rsum(use, 10) / rsum(floor, 10).where(lambda x: x > 0)
    post["usage_szn"] = csum(use) / csum(floor).where(lambda x: x > 0)
    asof = _asof(df, post.reindex(df.index), keys)
    df[list(asof.columns)] = asof
    df["min_trend"] = df["min_avg5"] - df["min_avg20"]
    return df


def add_return(df: pd.DataFrame, rotation_min: float | None = None) -> pd.DataFrame:
    """Games since he came back from his latest absence of RETURN_MIN_ABSENCE+ games, and its length.

    Only for a rotation player going into the absence (min_ewm >= rotation_min, default ROTATION_MIN). Known before tip-off:
    while missed_streak is that long he is "still out or back tonight" (0, and the streak so far). Otherwise the count is carried from his last game played: the first game after such an
    absence counts 1, each later game played adds 1. Sitting a game or two afterwards doesn't reset it.
    Season-scoped, like missed_streak: a March injury isn't a return in October, and a player who joined a new
    team out injured has no missed games before his debut (only head-extended players do). Serving must count
    missed_streak over his team's games the same way.
    """
    rotation_min = ROTATION_MIN if rotation_min is None else rotation_min
    keys = ["nba_player_id", "season"]
    # a rotation player going in (min_ewm is as of his last game played, so from before the absence):
    # runs of DNP-CDs for deep-bench players aren't injuries. Blank min_ewm = no game played yet this season;
    # that long an absence before a first game exists only for head-extended (last season's rotation) players.
    rotation = (df["min_ewm"] >= rotation_min) | df["min_ewm"].isna()
    out = (df["missed_streak"] >= RETURN_MIN_ABSENCE) & rotation
    p = df[df["played"] == 1]
    starts = out[p.index]                                         # played rows that end an absence
    block = starts.astype(int).groupby(_by(p, keys), sort=False).cumsum()
    post = pd.DataFrame(index=p.index)
    post["games_since_return"] = (p.groupby(keys + [block], sort=False).cumcount() + 1).where(block > 0)
    post["return_absence_len"] = p["missed_streak"].where(starts).groupby([p[k] for k in keys] + [block],
                                                                          sort=False).ffill()
    asof = _asof(df, post.reindex(df.index), keys)
    df["games_since_return"] = asof["games_since_return"].clip(upper=RETURN_WINDOW).where(~out, 0.0)
    df["return_absence_len"] = asof["return_absence_len"].where(~out, df["missed_streak"])
    return df


def add_position(df: pd.DataFrame, positions: pd.DataFrame | None) -> pd.DataFrame:
    """That season's ESPN position; for a season ESPN's pool lacks him, his nearest earlier one, else later one.
    Slots outside POSITIONS (none so far) and players ESPN never listed (~1% of rows) stay blank. A season of the
    frame with no pool at all raises (e.g. a new season before its first load): filling it from other seasons would
    give every player a stale label silently."""
    if positions is None:
        df["position"] = np.nan
        return df
    missing = sorted(set(df["season"].astype(int)) - set(positions["season"].astype(int)))
    if missing:
        raise ValueError(f"no ESPN player pool (positions) for seasons {missing}: load them (fbb.ingest) first")
    pos = positions.assign(position=positions["position"].map(POSITIONS)).dropna(subset=["position"])
    key = ["espn_player_id", "season"]
    pos = pos.drop_duplicates(key).astype({"espn_player_id": float, "season": int})
    rows = df[key].astype({"espn_player_id": float, "season": int}).drop_duplicates().dropna()
    grid = (pd.concat([rows, pos[key]]).drop_duplicates().sort_values(key)
              .merge(pos, on=key, how="left"))
    by = grid.groupby("espn_player_id", sort=False)["position"]
    grid["position"] = grid["position"].fillna(by.ffill()).fillna(by.bfill())
    df["position"] = df[key].astype({"espn_player_id": float}).merge(grid, on=key, how="left")["position"].to_numpy()
    return df


def add_team_context(df: pd.DataFrame, tg: pd.DataFrame, fresh_min: float | None = None) -> pd.DataFrame:
    """Schedule, team and opponent features, and the rotation teammates (min_ewm >= fresh_min, default
    ROTATION_MIN) who started sitting in his team's previous game."""
    fresh_min = ROTATION_MIN if fresh_min is None else fresh_min
    t = tg[["game_id", "team", "days_rest", "is_b2b", "team_games_last7", "team_game_no", "team_win_pct",
            "team_pace", "conf_rank", "playin_margin", "eliminated", "clinched_top6", "opp_pace", "opp_allowed_pts",
            "opp_allowed_reb", "opp_allowed_ast", "opp_allowed_fg3m", "opp_forced_tov", "opp_own_tov", "opp_own_fga"]]
    df = df.merge(t, on=["game_id", "team"], how="left")
    df["is_home"] = df["is_home"].astype(float)

    # rotation players who sat his team's previous game after playing recently, weighted by their minutes going into
    # it; minus himself. Read from that game's rows only (the team's game before this one), so known before tip-off.
    fresh = (df["played"] == 0) & (df["min_ewm"] >= fresh_min) & (df["missed_streak"] < FRESH_ABSENCE)
    own = pd.DataFrame({"game_id": df["game_id"], "team": df["team"], "nba_player_id": df["nba_player_id"],
                        "_om": df["min_ewm"].fillna(0) * fresh, "_os": df["_shots_ewm"].fillna(0) * fresh})
    tot = own.groupby(["game_id", "team"], as_index=False)[["_om", "_os"]].sum()
    order = tg[["season", "team", "game_id"]].copy()                     # tg is sorted by team, season, date
    order["prev_game_id"] = order.groupby(["team", "season"], sort=False)["game_id"].shift(1)
    prev = order.merge(tot.rename(columns={"game_id": "prev_game_id", "_om": "_tm", "_os": "_ts"}),
                       on=["prev_game_id", "team"], how="left")[["game_id", "team", "prev_game_id", "_tm", "_ts"]]
    n = len(df)
    df = df.merge(prev, on=["game_id", "team"], how="left")
    df = df.merge(own.rename(columns={"game_id": "prev_game_id"}), on=["prev_game_id", "team", "nba_player_id"],
                  how="left")
    if len(df) != n:
        raise ValueError("teammates out: duplicate rows")
    df["out_min_prev"] = df["_tm"].fillna(0) - df["_om"].fillna(0)
    df["out_shots_prev"] = df["_ts"].fillna(0) - df["_os"].fillna(0)
    return df.drop(columns=["prev_game_id", "_tm", "_ts", "_om", "_os"])


def add_prior_season(df: pd.DataFrame, ps: pd.DataFrame, pg: pd.DataFrame | None = None) -> pd.DataFrame:
    """This season's age and last season's per-game line; shrunk FG%/FT%. Last season's FG% and FT% come from
    its box-score totals in `pg` when that season is there (exact), else from the file's rounded per-game line."""
    ps = ps.rename(columns={"PLAYER_ID": "nba_player_id"})
    last = ps.assign(season=ps["season"] + 1)       # last season's line, keyed by the season it's used in
    m = pd.DataFrame({"nba_player_id": last["nba_player_id"], "season": last["season"],
                      "prior_gp": last["GP"], "prior_min": last["MIN"]})
    per_min = last["MIN"].where(last["MIN"] > 0)
    for s in RATE_STATS:
        m[f"prior_{s}_p36"] = last[s.upper()] / per_min * 36
    # last season's % from season totals (per game x games), pulled toward the league average
    k = LEAGUE_PRIOR_ATTEMPTS
    m["_prior_fg"] = (last["FGM"] * last["GP"] + k * LEAGUE_FG) / (last["FGA"] * last["GP"] + k)
    m["_prior_ft"] = (last["FTM"] * last["GP"] + k * LEAGUE_FT) / (last["FTA"] * last["GP"] + k)
    if pg is not None:
        tot = pg.groupby(["nba_player_id", "season"], as_index=False)[["fgm", "fga", "ftm", "fta"]].sum()
        tot = tot.assign(season=tot["season"] + 1)
        tot["_box_fg"] = (tot["fgm"] + k * LEAGUE_FG) / (tot["fga"] + k)
        tot["_box_ft"] = (tot["ftm"] + k * LEAGUE_FT) / (tot["fta"] + k)
        m = m.merge(tot[["nba_player_id", "season", "_box_fg", "_box_ft"]], on=["nba_player_id", "season"], how="outer")
        m["_prior_fg"] = m.pop("_box_fg").fillna(m["_prior_fg"])
        m["_prior_ft"] = m.pop("_box_ft").fillna(m["_prior_ft"])
    df = df.merge(m, on=["nba_player_id", "season"], how="left")

    age = ps[["nba_player_id", "season", "AGE"]].rename(columns={"AGE": "age"})
    df = df.merge(age, on=["nba_player_id", "season"], how="left")
    # no row for this season yet (the file lags): last known age plus the seasons since
    if df["age"].isna().any():
        latest = (ps.dropna(subset=["AGE"]).sort_values("season", kind="stable")
                    .drop_duplicates("nba_player_id", keep="last").set_index("nba_player_id"))
        since = df["season"] - df["nba_player_id"].map(latest["season"])
        df["age"] = df["age"].fillna((df["nba_player_id"].map(latest["AGE"]) + since).where(since > 0))

    fg0 = df["_prior_fg"].fillna(LEAGUE_FG)
    ft0 = df["_prior_ft"].fillna(LEAGUE_FT)
    df["fg_pct_shrunk"] = (df["_fgm"].fillna(0) + FG_PRIOR_ATTEMPTS * fg0) / (df["_fga"].fillna(0) + FG_PRIOR_ATTEMPTS)
    df["ft_pct_shrunk"] = (df["_ftm"].fillna(0) + FT_PRIOR_ATTEMPTS * ft0) / (df["_fta"].fillna(0) + FT_PRIOR_ATTEMPTS)
    return df


def add_make_history(df: pd.DataFrame, player_seasons: pd.DataFrame | None = None) -> pd.DataFrame:
    """MAKE_INPUTS, as of before each row's game: this season's makes and attempts in his earlier rows (games missed
    have a zero box score, so a running sum over the player-season minus the row itself), and last season's totals:
    from the frame's own rows when it holds his last season, else the file's per-game line x GP, else blank. Needs
    the whole history in `df` (build passes every row); rows keep their order. Before v6 this lived in
    fbb.ml.models and ran on whatever frame a model got, so a partial frame silently gave 0 attempts."""
    keys = ["nba_player_id", "season"]
    order = df.sort_values(keys + ["game_date"], kind="stable").index
    s = df.loc[order]
    out = df.copy()
    for c in MAKE_BOX:
        v = s[c].fillna(0)
        out.loc[order, f"mk_szn_{c}"] = (v.groupby([s[k] for k in keys], sort=False).cumsum() - v).to_numpy()
    tot = df.groupby(keys, as_index=False)[MAKE_BOX].sum()
    tot = tot.assign(season=tot["season"] + 1).rename(columns={c: f"mk_prev_{c}" for c in MAKE_BOX})
    if player_seasons is not None:
        ps = player_seasons.rename(columns={"PLAYER_ID": "nba_player_id"})
        csv = pd.DataFrame({"nba_player_id": ps["nba_player_id"], "season": ps["season"] + 1,
                            **{f"_csv_{c}": ps[c.upper()] * ps["GP"] for c in MAKE_BOX}})
        tot = tot.merge(csv, on=keys, how="outer")
        for c in MAKE_BOX:
            tot[f"mk_prev_{c}"] = tot[f"mk_prev_{c}"].fillna(tot.pop(f"_csv_{c}"))
    prev = out[keys].merge(tot, on=keys, how="left")
    if len(prev) != len(out):
        raise ValueError("duplicate player-season rows in the player-season file")
    for c in MAKE_BOX:
        out[f"mk_prev_{c}"] = prev[f"mk_prev_{c}"].to_numpy()
    return out


# ---------------------------------------------------------------------------------------------- reporting

def summary(df: pd.DataFrame) -> dict[str, float]:
    """Counts worth logging with every build."""
    out = {"rows": len(df), "players": df["nba_player_id"].nunique(), "games": df["game_id"].nunique(),
           "played_rows": int(df["played"].sum()), "missed_rows": int((1 - df["played"]).sum()),
           "extended_rows": int(df["extended"].sum())}
    for split, n in df["split"].value_counts().items():
        out[f"rows_{split}"] = int(n)
    return out


def catalog_markdown(df: pd.DataFrame | None = None) -> str:
    """The feature list as a Markdown table, with how often each is blank when df is given."""
    lines = [f"# Features v{FEATURE_VERSION}", "", "| group | feature | what and why | blank |", "|---|---|---|---|"]
    groups = {**FEATURES, "make_history (make% inputs, not tree features)": MAKE_INPUTS}
    for group, feats in groups.items():
        for name, why in feats.items():
            blank = f"{df[name].isna().mean():.1%}" if df is not None else ""
            lines.append(f"| {group} | `{name}` | {why} | {blank} |")
    return "\n".join(lines) + "\n"


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_suffix(rotation_min: float, fresh_min: float) -> str:
    """'' for the default build, else ' rot15' / ' fresh15' parts naming the cutoffs that differ."""
    parts = []
    if rotation_min != ROTATION_MIN:
        parts.append(f"rot{rotation_min:g}")
    if fresh_min != rotation_min:
        parts.append(f"fresh{fresh_min:g}")
    return "".join(f" {x}" for x in parts)


def positions_asof(positions: pd.DataFrame | None, season: int | None = None) -> str:
    """When the pool behind a season's positions was fetched (default: the current season), for the build's log."""
    season = config.current_season() if season is None else season
    if positions is None or "fetched_at" not in positions:
        return "unknown"
    got = pd.to_datetime(positions.loc[positions["season"] == season, "fetched_at"], utc=True)
    return got.max().isoformat() if len(got) else "none"


def log_to_mlflow(df: pd.DataFrame, path, rotation_min: float | None = None, fresh_min: float | None = None,
                  positions: pd.DataFrame | None = None) -> str:
    """One run in experiment `features`: the Parquet file and its hash, the catalog, blank rates, row counts."""
    import mlflow
    from fbb.ml import tracking

    rotation_min = ROTATION_MIN if rotation_min is None else rotation_min
    fresh_min = rotation_min if fresh_min is None else fresh_min
    cutoff = df["game_date"].max().date().isoformat()
    with tracking.start_run("features", run_name=f"features v{FEATURE_VERSION}{build_suffix(rotation_min, fresh_min)}",
                            data_cutoff=cutoff,
                            feature_version=FEATURE_VERSION) as run:
        mlflow.log_params({"seasons": f"{df.season.min()}-{df.season.max()}", "ewm_halflife": EWM_HALFLIFE,
                           "fg_prior_attempts": FG_PRIOR_ATTEMPTS, "ft_prior_attempts": FT_PRIOR_ATTEMPTS,
                           "rotation_min": rotation_min, "fresh_min": fresh_min, "fresh_absence": FRESH_ABSENCE,
                           "return_min_absence": RETURN_MIN_ABSENCE, "return_window": RETURN_WINDOW,
                           "playin_spots": PLAYIN_SPOTS, "direct_spots": DIRECT_SPOTS, "season_games": SEASON_GAMES,
                           "n_features": len(FEATURE_COLUMNS), "n_make_inputs": len(MAKE_INPUT_COLUMNS),
                           "splits": str(SPLITS),
                           f"positions_fetched_{config.current_season()}": positions_asof(positions),
                           "parquet_sha256": file_sha256(path)})
        mlflow.log_metrics(summary(df))
        mlflow.log_input(mlflow.data.from_pandas(df, source=str(path), name=f"features_v{FEATURE_VERSION}"),
                         context="training")
        mlflow.log_artifact(str(path))
        mlflow.log_text(catalog_markdown(df), "catalog.md")
        mlflow.log_text(df[INPUT_COLUMNS].isna().mean().round(4).to_csv(header=["blank_share"]), "blank_rates.csv")
    return run.info.run_id


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--no-log", action="store_true", help="don't log the build to MLflow")
    p.add_argument("--rotation-min", type=float, default=ROTATION_MIN,
                   help=f"rotation cutoff in recent minutes (default {ROTATION_MIN})")
    p.add_argument("--fresh-min", type=float, default=None,
                   help="cutoff for teammates out only (default: --rotation-min)")
    p.add_argument("--out", type=Path, default=None,
                   help="Parquet file to write (default: data/ml/features_v<N>[_rot<R>][_fresh<F>].parquet)")
    a = p.parse_args(argv)
    fresh = a.rotation_min if a.fresh_min is None else a.fresh_min
    a.out = a.out or OUT_DIR / f"features_v{FEATURE_VERSION}{build_suffix(a.rotation_min, fresh).replace(' ', '_')}.parquet"
    positions = load_positions()
    df = build(load_player_games(), load_player_seasons(), positions, rotation_min=a.rotation_min, fresh_min=fresh)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"{len(df):,} rows x {len(FEATURE_COLUMNS)} features + {len(MAKE_INPUT_COLUMNS)} make% inputs -> {a.out}")
    print(f"  positions for {config.current_season()}: pool fetched {positions_asof(positions)}")
    for k, v in summary(df).items():
        print(f"  {k}: {v:,}")
    if not a.no_log:
        print("MLflow run:", log_to_mlflow(df, a.out, a.rotation_min, fresh, positions))


if __name__ == "__main__":
    main()
