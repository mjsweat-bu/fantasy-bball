"""Model health for Similar players: do the lookalikes stay alike once the games are played?

One check a week. Go back to a Monday D, pick lookalikes with what was known that morning (the same profiles, match
cutoff and "cheaper" rule as the Trade page: similar_players), then compare their real box scores over the next
HORIZON days with the star's: the correlation of the two 9-category shapes, 1 = the same strengths and weaknesses.
The bar is what you'd get by position alone: the star's cheaper players at the same position, over the same days.

Profiles come from the projections served for the week before D (ml.player_projections keeps a past game's last
projection, made on or before its date) once they cover that week, and from season-to-date box scores before that:
serving began 2026-12-19. Each window says which in `source`. Nothing is stored: the history is recomputed.
"""
import numpy as np
import pandas as pd

import similar_players as sp

HORIZON, MIN_GAMES = 28, 8       # days graded; games both players need in them
SETTLE_DAYS = 21                 # days of season before the first check
STARS, SHOWN, CHEAPER = 50, 5, 25     # each top-50 star's 5 nearest among players 25+ places lower (the page's
                                      # "cheaper" rule; it shows up to 8)
SERVED_DAYS = 5                  # days of the week before D that need served projections to use them
FLAG_BELOW, FLAG_WEEKS = 0.45, 2      # flag: under every past window (lowest 0.476), or no better than position,
                                      # this many weeks running
# main() on seasons 2024-2026, 2026-12-22: 54 weekly windows with box-score profiles. Lookalikes won all 54.
TESTED = {"alike": 0.571, "position": 0.152, "low": 0.476}


def check(known, box, positions, D):
    """One window. known: projection-shaped rows (espn_player_id + similar_players.LINE columns) from before D;
    box: the season's box scores; positions: {espn id: position}. None when no star has both comparisons."""
    D = pd.Timestamp(D)
    Z = sp.profiles(known)
    after = box[(box["game_date"] >= D) & (box["game_date"] < D + pd.Timedelta(days=HORIZON))]
    n = after.groupby("espn_player_id").size()
    after = after[after["espn_player_id"].isin(n.index[n >= MIN_GAMES])]
    if Z.empty or after.empty:
        return None
    real = sp.profiles(after, min_minutes=0)
    R = pd.DataFrame(sp.shape_match(real), real.index, real.index)
    M = pd.DataFrame(sp.shape_match(Z), Z.index, Z.index)
    rank, rows = Z["rank"], []
    pos = pd.Series(positions).reindex(Z.index)
    for star in Z.index[rank <= STARS]:
        if star not in R.index:
            continue
        cheaper = Z.index[(rank >= rank[star] + CHEAPER) & (rank <= sp.MAX_RANK)]
        m = M.loc[star, cheaper]
        like = [i for i in m[m >= sp.MIN_MATCH].nlargest(SHOWN).index if i in R.index]
        same = [i for i in cheaper if pos[i] == pos[star] and i in R.index]
        if like and same:
            rows.append((R.loc[star, like].mean(), R.loc[star, same].mean()))
    if not rows:
        return None
    a, b = np.mean(rows, axis=0)
    return {"date": D.date(), "stars": len(rows), "alike": float(a), "position": float(b)}


def known_before(D, box, proj):
    """(rows, source): the served projections of the week before D when they cover it, else the season's box scores."""
    D = pd.Timestamp(D)
    if proj is not None and len(proj):
        p = proj[(proj["game_date"] >= D - pd.Timedelta(days=7)) & (proj["game_date"] < D)]
        if p["game_date"].nunique() >= SERVED_DAYS:
            return p, "projections"
    b = box[box["game_date"] < D]
    n = b.groupby("espn_player_id").size()
    return b[b["espn_player_id"].isin(n.index[n >= 5])], "box scores"


def health(box, proj, positions, today, season_end=None):
    """Every finished weekly window of the season, oldest first, and the flag: lookalikes under FLAG_BELOW, or no more
    alike than players at the same position, in each of the last FLAG_WEEKS windows. next: when the next check is due
    (None when the season ends before it could finish)."""
    box = box[(box["minutes"] > 0) & box["espn_player_id"].notna()].assign(
        espn_player_id=lambda b: b["espn_player_id"].astype(int))
    out = {"windows": [], "flag": False, "tested": TESTED, "horizon": HORIZON, "next": None, "flag_below": FLAG_BELOW}
    if box.empty:
        return out
    first, last = box["game_date"].min(), box["game_date"].max()
    D = first + pd.Timedelta(days=SETTLE_DAYS)
    D += pd.Timedelta(days=-D.weekday() % 7)                               # the next Monday
    while D + pd.Timedelta(days=HORIZON) < pd.Timestamp(today) and D + pd.Timedelta(days=HORIZON - 1) <= last:
        known, source = known_before(D, box, proj)
        w = check(known, box, positions, D)
        if w:
            out["windows"].append({**w, "source": source})
        D += pd.Timedelta(days=7)
    if season_end is None or D + pd.Timedelta(days=HORIZON - 1) <= pd.Timestamp(season_end):
        out["next"] = (D + pd.Timedelta(days=HORIZON + 1)).date()
    recent = out["windows"][-FLAG_WEEKS:]
    out["flag"] = len(recent) == FLAG_WEEKS and all(
        w["alike"] < FLAG_BELOW or w["alike"] <= w["position"] for w in recent)
    return out


def payload(season, today=None, read=None):
    """health() from the database, or empty windows and the reason in `note`. Reads only."""
    import datetime as dt

    from fbb.ml import breakout, projections
    from fbb.ml.score import ET
    if read is None:
        from fbb.db import read_sql as read
    try:
        box = breakout.load_box(season, read)
        pos = read("SELECT player_id, position FROM core.players").set_index("player_id")["position"].to_dict()
        try:
            proj = read(f"""SELECT x.espn_player_id, p.game_date, p.minutes, {', '.join('p.' + s for s in projections.STATS)}
                            FROM {projections.TABLE} p JOIN ref.player_xwalk x ON x.nba_player_id = p.nba_player_id
                            WHERE p.season = {int(season)} AND p.model_version <> 'v0' AND p.asof_date <= p.game_date
                              AND p.game_date < (now() AT TIME ZONE 'America/New_York')::date""")
            proj["game_date"] = pd.to_datetime(proj["game_date"])
        except Exception:                             # noqa: BLE001 (no table yet): box-score profiles instead
            proj = None
        return {**health(box, proj, pos, today or dt.datetime.now(ET).date(),
                         breakout.season_days(season, read)[1]), "note": None}
    except Exception as e:                            # noqa: BLE001 (no database, no network)
        return {"windows": [], "flag": False, "tested": TESTED, "horizon": HORIZON, "next": None,
                "flag_below": FLAG_BELOW, "note": f"couldn't check the lookalikes ({type(e).__name__})"}


def main():
    """Print this season's windows, and the same check on past seasons (the TESTED numbers)."""
    from fbb import config
    from fbb.db import read_sql
    from fbb.ml import breakout
    s = config.current_season()
    print(pd.DataFrame(payload(s)["windows"]).round(3).to_string())
    pos = read_sql("SELECT player_id, position FROM core.players").set_index("player_id")["position"].to_dict()
    past = pd.concat([pd.DataFrame(health(breakout.load_box(y), None, pos, "2100-01-01")["windows"]).assign(season=y)
                      for y in range(s - 3, s)])
    print(past.groupby("season")[["alike", "position", "stars"]].agg(["mean", "min", "count"]).round(3).to_string())
    print("TESTED =", past[["alike", "position"]].mean().round(3).to_dict(), "| windows won:",
          f"{(past.alike > past.position).mean():.0%} of {len(past)}")


if __name__ == "__main__":
    main()
