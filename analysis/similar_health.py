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

EXPERIMENT = "fbb-similar"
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


SPLIT = (20, 15, 15, 18)     # odd/even halves: games, minutes; season halves: games, minutes (first half only)


def split_test(box, season):
    """Two one-off checks of the method on a finished season's box scores. Odd games vs even games: how often a player's
    nearest profile in the other half is his own (first try, top 5). First half vs second half: how alike each top-50
    star's 5 nearest among players ranked 51-200 stay, against all of those
    cheaper players."""
    cols = ["z_" + c for c in sp.UI]
    b = box[(box["minutes"] > 0) & box["espn_player_id"].notna()].sort_values("game_date")
    k = b.groupby("espn_player_id").cumcount()

    def prof(x, games, minutes):
        n = x.groupby("espn_player_id").size()
        return sp.profiles(x[x["espn_player_id"].isin(n.index[n >= games])], min_minutes=minutes)

    a, c = prof(b[k % 2 == 0], *SPLIT[:2]), prof(b[k % 2 == 1], *SPLIT[:2])
    ids = a.index.intersection(c.index)
    X = np.corrcoef(a.loc[ids, cols].to_numpy(float), c.loc[ids, cols].to_numpy(float))[:len(ids), len(ids):]
    place = (X > np.diag(X)[:, None]).sum(1) + 1
    mid = b["game_date"].iloc[len(b) // 2]
    h1, h2 = prof(b[b["game_date"] < mid], *SPLIT[2:]), prof(b[b["game_date"] >= mid], SPLIT[2], 0)
    h1 = h1.loc[h1.index.intersection(h2.index)]
    M = pd.DataFrame(sp.shape_match(h1), h1.index, h1.index)
    R = pd.DataFrame(sp.shape_match(h2), h2.index, h2.index)
    stars, cheap = h1.index[:50], h1.index[50:200]
    return {"season": int(season), "players": len(ids), "same_player_first": float((place == 1).mean()),
            "same_player_top5": float((place <= 5).mean()), "same_player_guess": 1 / len(ids),
            "second_half_alike": float(np.mean([R.loc[i, M.loc[i, cheap].nlargest(SHOWN).index].mean() for i in stars])),
            "second_half_any_cheaper": float(R.loc[stars, cheap].to_numpy().mean())}


def main(argv=None):
    """Print this season's windows and the past-season checks (the TESTED numbers); --log also records them in MLflow."""
    import argparse

    from fbb import config
    from fbb.db import read_sql
    from fbb.ml import breakout
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--log", action="store_true", help=f"log one run to the MLflow experiment {EXPERIMENT}")
    a = ap.parse_args(argv)
    s = config.current_season()
    now = pd.DataFrame(payload(s)["windows"])
    pos = read_sql("SELECT player_id, position FROM core.players").set_index("player_id")["position"].to_dict()
    newest = read_sql(f"SELECT max(game_date) AS d FROM core.player_games WHERE season = {s} "
                      "AND season_type = 'Regular Season'")["d"].iloc[0]
    boxes = {y: breakout.load_box(y) for y in range(s - 3, s)}
    past = pd.concat([pd.DataFrame(health(x, None, pos, "2100-01-01")["windows"]).assign(season=y) for y, x in boxes.items()])
    split = pd.DataFrame([split_test(x, y) for y, x in boxes.items()])
    metrics = {"alike": past["alike"].mean(), "position": past["position"].mean(), "low": past["alike"].min(),
               "windows": len(past), "windows_won": (past["alike"] > past["position"]).mean(),
               **split.drop(columns=["season", "players"]).mean().to_dict(),
               **({"season_alike": now["alike"].mean(), "season_position": now["position"].mean()} if len(now) else {})}
    metrics = {k: float(v) for k, v in metrics.items()}
    print(now.round(3).to_string())
    print(past.groupby("season")[["alike", "position", "stars"]].agg(["mean", "min", "count"]).round(3).to_string())
    print(split.round(3).to_string())
    print(pd.Series(metrics).round(3).to_string())
    if a.log:
        log_run(metrics, now, past, split, list(boxes), newest)


def log_run(metrics, now, past, split, seasons, newest):
    """One run. Similar players has no fitted parameters, so there is no model file: the settings are the model."""
    import mlflow

    from fbb.ml import tracking
    with tracking.start_run(EXPERIMENT, run_name="similar players: checks", data_cutoff=str(newest),
                            tags={"kind": "check", "trained": "false"}) as run:
        mlflow.log_params({"method": "correlation of 9 category z-scores", "min_match": sp.MIN_MATCH, "max_rank": sp.MAX_RANK,
                           "min_minutes": sp.MIN_MINUTES, "horizon_days": HORIZON, "min_games": MIN_GAMES, "stars": STARS,
                           "lookalikes_per_star": SHOWN, "cheaper_places": CHEAPER, "flag_below": FLAG_BELOW,
                           "flag_weeks": FLAG_WEEKS, "seasons": ",".join(map(str, seasons)),
                           "split_half_games": SPLIT[0], "split_half_minutes": SPLIT[1], "season_half_games": SPLIT[2],
                           "season_half_minutes": SPLIT[3], "profiles": "box scores"})
        mlflow.log_metrics(metrics)
        for name, frame in (("weekly_windows", past), ("this_season_windows", now), ("split_test", split)):
            mlflow.log_text(frame.to_csv(index=False), f"{name}.csv")
        print("MLflow run", run.info.run_id, f"({EXPERIMENT})")


if __name__ == "__main__":
    main()
