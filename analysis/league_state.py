"""State of the league: the dashboard's League page (GET /api/league), one league-wide payload.

    from league_state import build
    payload = build(2027)          # reads sql/analysis/league_*.sql (read-only)

Everything but build() is pure (DataFrames in, dicts out), so it's tested offline (tests/test_league_state.py).

Rules the numbers follow:
- **Managers are the all-time identity, not teams.** Team ids and names change between seasons, so every
  season's team is mapped to its primary owner (core.team_owners.is_primary). Co-owners are listed with the
  team but don't get records of their own. A team with no owner at all gets a placeholder manager of its own.
- **Owners, not team names.** build() passes the teams through fbb.owners.anonymize_teams, so every name in the
  payload is an owner label ("First L.") and abbreviations are owner initials; ESPN team names never leave here.
- **Which games count.** Byes don't. Matchups where neither side has any stats ("void": 2020's weeks after the
  NBA shut down, scored 0-0, and one 0-0-9 week in 2026) don't, even though ESPN handed out results.
  Regular season and **winners-bracket** playoff games count; consolation games don't. core.matchups has no
  playoff tier for these seasons, so the bracket is rebuilt: the seeded teams (seed <= playoff_teams) start
  alive and a playoff loss knocks a team out (a tie: the worse seed); a playoff-week game between two live teams
  is a playoff game. That's for W-L records, luck and the playoff record. Streaks and bench losses take every
  game played, consolation games included (voids still skipped).
- **Formats.** 2020-21 were points leagues, 2022 on are 9-category: W-L records span every season,
  category numbers (category record, all-play, records book, bench) are 2022 on.
- FG% and FT% are summed makes over summed attempts. TO is lower-is-better (ranks and comparisons flip).
- Titles, finals and best finish are ESPN's final_rank. A season whose playoffs weren't played (2020: every
  playoff game void) has final ranks that just follow the seeds: its title still counts (flagged on the page),
  but it adds nothing to playoff appearances, finals or best finish.
- Weeks are ESPN's matchup periods; "days" is how many fantasy days ESPN put in each (single-week records use
  normal 7-day weeks only, so the short opening week and two-week weeks don't distort them).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fbb.league import CATS

COUNTS = ["PTS", "REB", "AST", "3PM", "STL", "BLK", "TO"]
LOW = {"TO"}                                   # lower is better
CAT_FORMATS = {"H2H_CATEGORY", "H2H_MOST_CATEGORIES"}
COUNTED = ("regular", "playoff")               # stages that count for records
EPS = 1e-9
TOP = 8                                        # rows per records-book list
RESULT = {"HOME": ("W", "L"), "AWAY": ("L", "W"), "TIE": ("T", "T")}


def _int(x):
    return None if x is None or x != x else int(x)


def _num(x, digits=3):
    return None if x is None or x != x else round(float(x), digits)


def wlt(results) -> dict:
    """{"w", "l", "t"} counts of 'W' / 'L' / 'T' in an iterable of results (None and others ignored)."""
    r = list(results)
    return {"w": r.count("W"), "l": r.count("L"), "t": r.count("T")}


def pct(w, l, t=0):
    """Win share with ties as half; None with no games."""
    n = w + l + t
    return None if n == 0 else float((w + 0.5 * t) / n)


# ---------------------------------------------------------------- managers
def team_managers(teams: pd.DataFrame) -> pd.DataFrame:
    """league_teams.sql rows (one per team per owner) -> one row per (season, team_id) with its manager:
    member_id of the primary owner (else the first owner listed; a team with no owner gets the placeholder
    'team:<season>:<team_id>'), manager_name, and co_owners (the other owners' display names)."""
    rows = []
    for (season, team_id), g in teams.groupby(["season", "team_id"], sort=True):
        first = g.iloc[0]
        owned = g[g.member_id.notna()]
        prim = owned[owned.is_primary.fillna(False).astype(bool)]
        lead = prim.iloc[0] if len(prim) else (owned.iloc[0] if len(owned) else None)
        key = lead.member_id if lead is not None else f"team:{season}:{team_id}"
        name = lead.display_name if lead is not None else None
        co = [n for m, n in zip(owned.member_id, owned.display_name) if m != key and n]
        rows.append({"season": int(season), "team_id": int(team_id), "member_id": key,
                     "team_name": (first.team_name.strip() if isinstance(first.team_name, str) else "") or f"Team {team_id}",
                     "manager_name": name if name == name else None, "co_owners": co,
                     **{k: first[k] for k in ("abbrev", "wins", "losses", "ties", "playoff_seed",
                                              "final_rank", "acquisitions", "trades", "faab_spent") if k in g}})
    return pd.DataFrame(rows)


def manager_ids(owners: pd.DataFrame) -> dict:
    """member_id -> small int id, in order of first season (then member_id), so ids are stable within a payload."""
    first = owners.groupby("member_id").season.min().reset_index().sort_values(["season", "member_id"])
    return {m: i + 1 for i, m in enumerate(first.member_id)}


# ---------------------------------------------------------------- games
def classify(matchups: pd.DataFrame, seasons: pd.DataFrame, seeds: dict) -> pd.DataFrame:
    """Adds `status` (final / live / upcoming / void / bye) and `stage` (regular / playoff / consolation).
    seeds: {(season, team_id): playoff_seed}. See the module docstring for the rules."""
    m = matchups.copy()
    s = seasons.set_index("season")
    bye = m.away_team_id.isna()
    decided = m.winner.isin(list(RESULT))
    is_cat = m.season.map(s.scoring_type).isin(CAT_FORMATS)
    no_pts = m.home_points.fillna(0).eq(0) & m.away_points.fillna(0).eq(0)
    no_cats = (m.home_cat_wins.fillna(0) + m.away_cat_wins.fillna(0)).eq(0)
    void = decided & ~bye & np.where(is_cat, no_cats, no_pts)
    current = m.season.map(s.current_matchup_period)
    m["status"] = np.select([bye, void, decided, m.matchup_period <= current],
                            ["bye", "void", "final", "live"], "upcoming")

    stage = pd.Series(np.where(m.is_playoff.fillna(False).astype(bool), "consolation", "regular"), index=m.index)
    for season, g in m[m.is_playoff.fillna(False).astype(bool) & ~bye].groupby("season"):
        n = s.playoff_teams.get(season)
        alive = {t for (ss, t), sd in seeds.items() if ss == season and sd == sd and sd is not None
                 and n is not None and sd <= n}
        for _, gp in g.groupby("matchup_period", sort=True):
            out = set()
            for idx, r in gp.iterrows():
                h, a = int(r.home_team_id), int(r.away_team_id)
                if h in alive and a in alive:
                    stage[idx] = "playoff"
                    if r.winner == "HOME":
                        out.add(a)
                    elif r.winner == "AWAY":
                        out.add(h)
                    elif r.winner == "TIE":                  # a tie knocks out the worse (higher) seed
                        out.add(a if _seed(seeds, season, a) > _seed(seeds, season, h) else h)
            alive -= out
    m["stage"] = stage
    return m


def _seed(seeds: dict, season, team) -> float:
    sd = seeds.get((season, team))
    return float("inf") if sd is None or sd != sd else float(sd)


def team_games(m: pd.DataFrame, owners: pd.DataFrame) -> pd.DataFrame:
    """classify()'d matchups -> one row per team per game (byes dropped), with both managers and `counts`
    (a final regular-season or winners-bracket game)."""
    g = m[m.status != "bye"]
    res = g.winner.map(lambda w: RESULT.get(w, (None, None)))
    common = {c: g[c].to_numpy() for c in ("season", "matchup_id", "matchup_period", "stage", "status")}
    common["days"] = g["days"].to_numpy() if "days" in g else np.nan
    sides = []
    for me, opp, i in (("home", "away", 0), ("away", "home", 1)):
        sides.append(pd.DataFrame({
            **common,
            "team_id": g[f"{me}_team_id"].astype(int).to_numpy(), "opp_id": g[f"{opp}_team_id"].astype(int).to_numpy(),
            "cat_w": g[f"{me}_cat_wins"].to_numpy(), "cat_l": g[f"{opp}_cat_wins"].to_numpy(), "cat_t": g.cat_ties.to_numpy(),
            "pts": g[f"{me}_points"].to_numpy(), "opp_pts": g[f"{opp}_points"].to_numpy(),
            "result": [r[i] for r in res], "is_home": me == "home"}))
    out = pd.concat(sides, ignore_index=True)
    own = owners[["season", "team_id", "manager", "team_name"]]
    out = out.merge(own, on=["season", "team_id"], how="left")
    out = out.merge(own.rename(columns={"team_id": "opp_id", "manager": "opp_manager", "team_name": "opp_team_name"}),
                    on=["season", "opp_id"], how="left")
    out["counts"] = out.status.eq("final") & out.stage.isin(COUNTED)
    return out.sort_values(["season", "matchup_period", "matchup_id", "is_home"], ascending=[True, True, True, False],
                           ignore_index=True)


# ---------------------------------------------------------------- categories
def week_totals(cats: pd.DataFrame) -> pd.DataFrame:
    """league_categories.sql rows -> the 9 categories per team per matchup, FG% / FT% from makes and
    attempts (None with no attempts)."""
    w = cats.copy()
    for c in COUNTS + ["FGM", "FGA", "FTM", "FTA"]:
        w[c] = pd.to_numeric(w[c], errors="coerce").astype(float)
    w["FG%"] = w.FGM / w.FGA.where(w.FGA > 0)
    w["FT%"] = w.FTM / w.FTA.where(w.FTA > 0)
    return w


def all_play(weeks: pd.DataFrame) -> pd.DataFrame:
    """Each team against every other team in the same week: season, matchup_period, team_id and the
    matchup-level all-play record ap_w / ap_l / ap_t (more categories won = a win), plus ap_n opponents.
    Team-weeks with no field-goal attempts (an empty or void week) sit out."""
    rows = []
    sign = np.array([-1.0 if c in LOW else 1.0 for c in CATS])
    live = weeks[weeks.FGA.fillna(0) > 0]
    for (season, period), g in live.groupby(["season", "matchup_period"], sort=True):
        X = g[CATS].to_numpy(float)
        d = (X[:, None, :] - X[None, :, :]) * sign
        d = np.where(np.isnan(d) | (np.abs(d) < EPS), 0.0, d)
        net = (d > 0).sum(2) - (d < 0).sum(2)
        np.fill_diagonal(net, 0)
        n = len(g) - 1
        for i, tid in enumerate(g.team_id.to_numpy()):
            w, l = int((net[i] > 0).sum()), int((net[i] < 0).sum())
            rows.append({"season": int(season), "matchup_period": int(period), "team_id": int(tid),
                         "ap_w": w, "ap_l": l, "ap_t": n - w - l, "ap_n": n})
    return pd.DataFrame(rows, columns=["season", "matchup_period", "team_id", "ap_w", "ap_l", "ap_t", "ap_n"])


def luck(games: pd.DataFrame, ap: pd.DataFrame) -> pd.DataFrame:
    """Counted regular-season games joined to their week's all-play: per row, actual = W 1 / T 0.5 / L 0 and
    expected = all-play win share that week. luck = actual - expected, summed by whoever groups it."""
    g = games[games.counts & games.stage.eq("regular")].merge(ap, on=["season", "matchup_period", "team_id"])
    g = g[g.ap_n > 0].copy()
    g["actual"] = g.result.map({"W": 1.0, "T": 0.5, "L": 0.0})
    g["expected"] = (g.ap_w + 0.5 * g.ap_t) / g.ap_n
    return g


def strength(weeks: pd.DataFrame) -> pd.DataFrame:
    """Season totals per team (FG% / FT% from summed makes and attempts) over the given weeks, counting
    categories as per-week averages, and rank_<cat> (1 = best; TO: fewest is best)."""
    if weeks.empty:
        return pd.DataFrame(columns=["team_id", "weeks"] + CATS)
    g = weeks.groupby("team_id")
    out = g[COUNTS].sum().div(g.size(), axis=0)
    out["FG%"] = g.FGM.sum() / g.FGA.sum().where(g.FGA.sum() > 0)
    out["FT%"] = g.FTM.sum() / g.FTA.sum().where(g.FTA.sum() > 0)
    out["weeks"] = g.size()
    for c in CATS:
        out["rank_" + c] = out[c].rank(ascending=c in LOW, method="min")
    return out.reset_index()


# ---------------------------------------------------------------- streaks and head-to-head
def runs(results) -> list[tuple[str, int, int, int]]:
    """Every maximal run of 'W' or 'L' in a result sequence as (result, length, start, end) indices.
    A tie (or anything else) ends a run."""
    out, cur, start = [], None, 0
    seq = list(results)
    for i, r in enumerate(seq + [None]):
        if r != cur:
            if cur in ("W", "L"):
                out.append((cur, i - start, start, i - 1))
            cur, start = r, i
    return out


def current_streak(results) -> str | None:
    """'W3', 'L1', 'T1' for the run the sequence ends on; None when empty."""
    seq = [r for r in results if r]
    if not seq:
        return None
    n = 1
    while n < len(seq) and seq[-1 - n] == seq[-1]:
        n += 1
    return f"{seq[-1]}{n}"


def head_to_head(games: pd.DataFrame) -> list[dict]:
    """Counted games -> one entry per pair of managers (a < b), from a's side: W-L-T, the category record
    over their category-era games, winners-bracket playoff record, and the last meeting."""
    g = games[games.counts & games.manager.notna() & games.opp_manager.notna()]
    g = g[g.manager < g.opp_manager]
    out = []
    for (a, b), x in g.groupby(["manager", "opp_manager"], sort=True):
        x = x.sort_values(["season", "matchup_period"])
        cat = x[x.cat_w.notna() & ((x.cat_w + x.cat_l + x.cat_t) > 0)]
        po = x[x.stage.eq("playoff")]
        last = x.iloc[-1]
        out.append({"a": int(a), "b": int(b), **wlt(x.result),
                    "cat_games": len(cat), "cat_w": int(cat.cat_w.sum()), "cat_l": int(cat.cat_l.sum()),
                    "cat_t": int(cat.cat_t.sum()), "playoff": wlt(po.result),
                    "last": _meeting(last)})
    return out


def _meeting(r) -> dict:
    return {"season": int(r.season), "week": int(r.matchup_period), "result": r.result, "stage": r.stage,
            "score": _score(r)}


def _score(r) -> str:
    """'5-4' / '4-4-1' in category seasons, points otherwise."""
    if r.cat_w == r.cat_w and r.cat_w is not None and (r.cat_w + r.cat_l + r.cat_t) > 0:
        return f"{int(r.cat_w)}-{int(r.cat_l)}" + (f"-{int(r.cat_t)}" if r.cat_t else "")
    if r.pts == r.pts and r.pts is not None:
        return f"{r.pts:g}-{r.opp_pts:g}"
    return ""


def flip(h: dict) -> dict:
    """A head_to_head() entry seen from b's side."""
    return {**h, "a": h["b"], "b": h["a"], "w": h["l"], "l": h["w"], "cat_w": h["cat_l"], "cat_l": h["cat_w"],
            "playoff": {"w": h["playoff"]["l"], "l": h["playoff"]["w"], "t": h["playoff"]["t"]},
            "last": {**h["last"], "result": {"W": "L", "L": "W"}.get(h["last"]["result"], h["last"]["result"]),
                     "score": _flip_score(h["last"]["score"])}}


def _flip_score(s: str) -> str:
    p = s.split("-")
    return "-".join([p[1], p[0]] + p[2:]) if len(p) >= 2 else s


# ---------------------------------------------------------------- records book
def _game_ref(r) -> dict:
    return {"season": int(r.season), "week": int(r.matchup_period), "stage": r.stage,
            "winner": _int(r.manager), "loser": _int(r.opp_manager),
            "winner_team": r.team_name, "loser_team": r.opp_team_name, "score": _score(r)}


def blowouts(games: pd.DataFrame, top=TOP) -> list[dict]:
    """Category-era counted wins by the widest category margin (9-0 first), most recent first within a margin."""
    w = games[games.counts & games.result.eq("W") & games.cat_w.notna() & ((games.cat_w + games.cat_l) > 0)].copy()
    w["margin"] = w.cat_w - w.cat_l
    w = w.sort_values(["margin", "season", "matchup_period"], ascending=[False, False, False]).head(top)
    return [{**_game_ref(r), "margin": int(r.margin)} for r in w.itertuples()]


def closest(games: pd.DataFrame, weeks: pd.DataFrame, top=TOP) -> list[dict]:
    """Category-era counted games won by one category, ranked by how thin the closest category the winner won
    was (relative margin |a-b| / max(|a|, |b|)): flip that one and the week goes the other way."""
    w = games[games.counts & games.result.eq("W") & games.cat_w.notna() & ((games.cat_w - games.cat_l) == 1)]
    if w.empty or weeks.empty:
        return []
    v = weeks.set_index(["season", "matchup_id", "team_id"])
    rows = []
    for r in w.itertuples():
        try:
            a, b = v.loc[(r.season, r.matchup_id, r.team_id)], v.loc[(r.season, r.matchup_id, r.opp_id)]
        except KeyError:
            continue
        best = None
        for c in CATS:
            x, y = a[c], b[c]
            if x != x or y != y or abs(x - y) < EPS or ((x > y) == (c in LOW)):
                continue                                  # not a category the winner won
            rel = abs(x - y) / max(abs(x), abs(y), EPS)
            if best is None or rel < best[0]:
                best = (rel, c, x, y)
        if best:
            rows.append({**_game_ref(r), "cat": best[1], "winner_value": float(best[2]), "loser_value": float(best[3]),
                         "rel": best[0]})
    rows.sort(key=lambda d: (d["rel"], -d["season"], -d["week"]))
    return rows[:top]


def week_highs(games: pd.DataFrame, weeks: pd.DataFrame, top=3) -> dict:
    """Best single weeks per category: counted regular-season 7-day weeks of the category era. For TO it's the
    most (the record nobody wants). {cat: [{value, manager, team, season, week}]}"""
    g = games[games.counts & games.stage.eq("regular") & games.days.eq(7)]
    x = g.merge(weeks, on=["season", "matchup_id", "team_id"], suffixes=("", "_w"))
    out = {}
    for c in CATS:
        y = x[x[c].notna()].sort_values([c, "season", "matchup_period"], ascending=[False, False, False]).head(top)
        out[c] = [{"value": float(r[c]), "manager": _int(r.manager), "team": r.team_name, "season": int(r.season),
                   "week": int(r.matchup_period)} for _, r in y.iterrows()]
    return out


def season_cat_records(games: pd.DataFrame, current: int, top=TOP) -> list[dict]:
    """Best category records over a finished regular season (category era), by category win share."""
    g = games[games.counts & games.stage.eq("regular") & games.cat_w.notna() & (games.season < current)]
    g = g[(g.cat_w + g.cat_l + g.cat_t) > 0]
    if g.empty:
        return []
    s = g.groupby(["manager", "season"]).agg(team=("team_name", "first"), w=("cat_w", "sum"), l=("cat_l", "sum"),
                                              t=("cat_t", "sum"), weeks=("cat_w", "size")).reset_index()
    s["pct"] = (s.w + 0.5 * s.t) / (s.w + s.l + s.t)
    s = s.sort_values(["pct", "w"], ascending=False).head(top)
    return [{"manager": int(r.manager), "team": r.team, "season": int(r.season), "w": int(r.w), "l": int(r.l),
             "t": int(r.t), "weeks": int(r.weeks), "pct": float(r.pct)} for r in s.itertuples()]


def streak_records(games: pd.DataFrame, current_managers=None, top=5) -> dict:
    """Longest win and loss streaks over every game played (final and not void: consolation games too), across
    seasons, top `top` each, with first and last game. `active`: the streak runs through the manager's latest game
    and the manager has a team this season (current_managers; None = everyone)."""
    found = []
    for mgr, x in games[games.status.eq("final") & games.manager.notna()].groupby("manager"):
        x = x.sort_values(["season", "matchup_period"])
        res = list(x.result)
        for kind, n, i, j in runs(res):
            a, b = x.iloc[i], x.iloc[j]
            found.append({"kind": kind, "manager": int(mgr), "length": n,
                          "from": {"season": int(a.season), "week": int(a.matchup_period)},
                          "to": {"season": int(b.season), "week": int(b.matchup_period)},
                          "active": j == len(res) - 1 and (current_managers is None or mgr in current_managers)})
    out = {}
    for kind, key in (("W", "win"), ("L", "loss")):
        k = [f for f in found if f["kind"] == kind]
        k.sort(key=lambda f: (-f["length"], -f["to"]["season"], -f["to"]["week"]))
        out[key] = k[:top]
    return out


# ---------------------------------------------------------------- bench
def bench_summary(bench: pd.DataFrame, games: pd.DataFrame, current: int, recent=20) -> dict:
    """league_bench_weeks.sql rows (any seasons) -> per manager weeks lost to the bench (lost, but would have won
    with the bench players who played on days a starter didn't) all-time and this season, plus the `recent` most
    recent such weeks. Every game played counts (final, not void), consolation games too: a game lost is a game
    lost."""
    if bench.empty:
        return {"managers": [], "weeks": []}
    keep = games[games.status.eq("final")][["season", "matchup_id", "team_id", "manager", "opp_manager", "team_name",
                                "opp_team_name", "matchup_period", "cat_w", "cat_l", "cat_t", "stage", "pts",
                                "opp_pts"]]
    b = bench.drop(columns=[c for c in ("matchup_period", "opponent_id") if c in bench]).merge(
        keep, on=["season", "matchup_id", "team_id"])
    b["lost_to_bench"] = b.result.eq("L") & (b.wins_with_bench > b.losses_with_bench)
    per = []
    for mgr, x in b.groupby("manager"):
        cur = x[x.season == current]
        per.append({"manager": int(mgr), "weeks_lost": int(x.lost_to_bench.sum()),
                    "games_left": int(x.games_left_on_bench.sum()), "weeks": len(x),
                    "season_weeks_lost": int(cur.lost_to_bench.sum()), "season_games_left": int(cur.games_left_on_bench.sum())})
    lost = b[b.lost_to_bench].sort_values(["season", "matchup_period"], ascending=False).head(recent)
    weeks = [{"season": int(r.season), "week": int(r.matchup_period), "manager": int(r.manager),
              "opp": _int(r.opp_manager), "team": r.team_name, "opp_team": r.opp_team_name, "score": _score(r),
              "with_bench": f"{int(r.wins_with_bench)}-{int(r.losses_with_bench)}",
              "games_left": int(r.games_left_on_bench)} for r in lost.itertuples()]
    return {"managers": per, "weeks": weeks}


# ---------------------------------------------------------------- payload
def payload(seasons: pd.DataFrame, teams: pd.DataFrame, matchups: pd.DataFrame, cats: pd.DataFrame,
            bench: pd.DataFrame, season: int) -> dict:
    """Everything the League page shows, from the five league_*.sql results."""
    seasons = seasons.sort_values("season").reset_index(drop=True)
    s_idx = seasons.set_index("season")
    is_cat = {int(s): t in CAT_FORMATS for s, t in zip(seasons.season, seasons.scoring_type)}

    owners = team_managers(teams)
    ids = manager_ids(owners)
    owners["manager"] = owners.member_id.map(ids)
    seeds = {(int(r.season), int(r.team_id)): r.playoff_seed for r in owners.itertuples()}

    m = classify(matchups, seasons, seeds)
    games = team_games(m, owners)
    # a season whose playoffs weren't played (2020: every playoff game void): ESPN's final ranks just follow the seeds
    played = set(m[m.stage.eq("playoff") & m.status.eq("final")].season)
    no_playoffs = {int(x) for x in m[m.is_playoff.fillna(False).astype(bool)].season.unique() if x not in played}
    weeks = week_totals(cats) if not cats.empty else week_totals(pd.DataFrame(columns=["season", "matchup_id", "matchup_period", "team_id"] + COUNTS + ["FGM", "FGA", "FTM", "FTA"]))
    ap = all_play(weeks)
    lk = luck(games, ap)

    cur = s_idx.loc[season] if season in s_idx.index else None
    period = int(cur.current_matchup_period) if cur is not None and cur.current_matchup_period == cur.current_matchup_period else None
    regular_weeks = _int(cur.regular_season_matchups) if cur is not None else None
    # a past season is over; so is this one once ESPN has final ranks for every team
    ranked = owners.groupby("season").final_rank.apply(lambda r: bool(len(r)) and bool(r.notna().all()))
    finished = {int(s): bool(s < season or ranked.get(s, False)) for s in seasons.season}
    playoff_n = {int(s): _int(n) for s, n in zip(seasons.season, seasons.playoff_teams)}

    # managers
    mgrs = []
    for member, mid in ids.items():
        o = owners[owners.member_id == member].sort_values("season")
        last = o.iloc[-1]
        now = o[o.season == season]
        mgrs.append({"id": mid, "name": last.manager_name if isinstance(last.manager_name, str) else last.team_name, "team_name": last.team_name,
                     "abbrev": last.abbrev, "team_id": int(now.team_id.iloc[0]) if len(now) else None,
                     "active": bool(len(now)), "co_owners": list(now.co_owners.iloc[0]) if len(now) else [],
                     "seasons": [int(x) for x in o.season]})

    # all-time by manager
    counted = games[games.counts]
    all_time = []
    for mgr, o in owners.groupby("manager"):
        g = counted[counted.manager == mgr]
        reg, po = g[g.stage.eq("regular")], g[g.stage.eq("playoff")]
        cat = reg[reg.season.map(is_cat) & reg.cat_w.notna()]
        done = o[o.season.map(finished)]
        real = done[~done.season.isin(no_playoffs)]          # titles keep every season; the rest skip unplayed playoffs
        made = real[[sd == sd and sd is not None and playoff_n.get(int(s)) is not None and sd <= playoff_n[int(s)]
                     for s, sd in zip(real.season, real.playoff_seed)]]
        ranks = real.final_rank.dropna()
        ml = lk[lk.manager == mgr]
        r = wlt(reg.result)
        all_time.append({
            "manager": int(mgr), "seasons": len(o), **r, "pct": pct(r["w"], r["l"], r["t"]),
            "playoff": wlt(po.result),
            "cat_w": int(cat.cat_w.sum()), "cat_l": int(cat.cat_l.sum()), "cat_t": int(cat.cat_t.sum()),
            "cat_pct": pct(cat.cat_w.sum(), cat.cat_l.sum(), cat.cat_t.sum()),
            "playoffs": len(made), "finals": int((ranks <= 2).sum()), "titles": int((done.final_rank == 1).sum()),
            "title_seasons": [int(s) for s, rk in zip(done.season, done.final_rank) if rk == 1],
            "best_finish": _int(ranks.min()) if len(ranks) else None,
            "luck": _num(ml.actual.sum() - ml.expected.sum(), 2) if len(ml) else None,
            "sweeps": int((cat.cat_w == 9).sum()), "swept": int((cat.cat_l == 9).sum()),
            "moves": int(o.acquisitions.fillna(0).sum()), "trades": int(o.trades.fillna(0).sum()),
            "faab": int(o.faab_spent.fillna(0).sum()),
            "moves_season": _int(o[o.season == season].acquisitions.sum()) if (o.season == season).any() else None,
            "trades_season": _int(o[o.season == season].trades.sum()) if (o.season == season).any() else None,
        })

    # finishes by season (this season: the current seed, provisional)
    finishes = [{"manager": int(r.manager), "season": int(r.season),
                 "rank": _int(r.final_rank) if finished[int(r.season)] else _int(r.playoff_seed),
                 "seed": _int(r.playoff_seed), "provisional": not finished[int(r.season)]}
                for r in owners.sort_values(["manager", "season"]).itertuples()]

    # this season
    now = owners[owners.season == season]
    sg = games[games.season == season]
    done_weeks = sg[sg.counts & sg.stage.eq("regular")]
    sw = weeks.merge(done_weeks[["season", "matchup_id", "team_id"]], on=["season", "matchup_id", "team_id"])
    st = strength(sw).set_index("team_id") if len(sw) else None
    standings = []
    for r in now.sort_values(["playoff_seed", "team_id"]).itertuples():
        g = done_weeks[done_weeks.team_id == r.team_id]
        apl = lk[(lk.season == season) & (lk.team_id == r.team_id)]
        a = ap.merge(g[["season", "matchup_period", "team_id"]], on=["season", "matchup_period", "team_id"])
        row = {"team_id": int(r.team_id), "manager": int(r.manager), "team_name": r.team_name, "abbrev": r.abbrev,
               "w": _int(r.wins), "l": _int(r.losses), "t": _int(r.ties), "seed": _int(r.playoff_seed),
               "cat_w": int(g.cat_w.sum()), "cat_l": int(g.cat_l.sum()), "cat_t": int(g.cat_t.sum()),
               "ap_w": int(a.ap_w.sum()), "ap_l": int(a.ap_l.sum()), "ap_t": int(a.ap_t.sum()),
               "exp_w": _num(apl.expected.sum(), 2) if len(apl) else None,
               "luck": _num(apl.actual.sum() - apl.expected.sum(), 2) if len(apl) else None,
               "streak": current_streak(g.sort_values("matchup_period").result),
               "cats": None, "ranks": None}
        if st is not None and r.team_id in st.index:
            x = st.loc[r.team_id]
            row["cats"] = {c: _num(x[c], 4 if c.endswith("%") else 1) for c in CATS}
            row["ranks"] = {c: _int(x["rank_" + c]) for c in CATS}
        standings.append(row)

    # this week
    h2h = head_to_head(games)
    pair = {(h["a"], h["b"]): h for h in h2h}
    pair.update({(h["b"], h["a"]): flip(h) for h in h2h})
    wk = m[(m.season == season) & (m.matchup_period == period) & m.away_team_id.notna()] if period else m.iloc[0:0]
    vals = weeks[(weeks.season == season)].set_index(["matchup_id", "team_id"]) if len(weeks) else None
    team_row = now.set_index("team_id")
    cards = []
    for r in wk.itertuples():
        side = {}
        for k, tid in (("home", int(r.home_team_id)), ("away", int(r.away_team_id))):
            t = team_row.loc[tid] if tid in team_row.index else None
            v = vals.loc[(r.matchup_id, tid)] if vals is not None and (r.matchup_id, tid) in vals.index else None
            side[k] = {"team_id": tid, "manager": _int(t.manager) if t is not None else None,
                       "team_name": t.team_name if t is not None else None,
                       "w": _int(t.wins) if t is not None else None, "l": _int(t.losses) if t is not None else None,
                       "t": _int(t.ties) if t is not None else None, "seed": _int(t.playoff_seed) if t is not None else None,
                       "cats": None if v is None else {c: _num(v[c], 4 if c.endswith("%") else 1) for c in CATS}}
        hm, am = side["home"]["manager"], side["away"]["manager"]
        h = pair.get((hm, am))
        cards.append({"matchup_id": int(r.matchup_id), "stage": r.stage, "status": r.status,
                      "score": {"home": _int(r.home_cat_wins), "away": _int(r.away_cat_wins), "ties": _int(r.cat_ties)},
                      "home": side["home"], "away": side["away"],
                      "h2h": None if h is None else {k: h[k] for k in ("w", "l", "t", "last")}})

    void = m[m.status == "void"]
    as_of = cur.fetched_at if cur is not None else None
    return {
        "season": int(season), "week": period, "regular_weeks": regular_weeks, "as_of": as_of,
        "is_categories": is_cat.get(int(season), True),
        "seasons": [{"season": int(r.season), "format": "categories" if r.scoring_type in CAT_FORMATS else "points",
                     "teams": _int(r.num_teams), "regular_weeks": _int(r.regular_season_matchups),
                     "playoff_teams": _int(r.playoff_teams), "finished": finished[int(r.season)],
                     "void_games": int((void.season == r.season).sum()),
                     "playoffs_played": int(r.season) not in no_playoffs} for r in seasons.itertuples()],
        "managers": mgrs,
        "this_week": {"week": period, "playoffs": bool(regular_weeks and period and period > regular_weeks),
                      "matchups": cards},
        "standings": standings,
        "all_time": all_time,
        "finishes": finishes,
        "h2h": h2h,
        "records": {"blowouts": blowouts(games), "closest": closest(games, weeks), "streaks": streak_records(games, set(owners[owners.season == season].manager)),
                    "week_highs": week_highs(games, weeks), "season_cats": season_cat_records(games, season)},
        "bench": bench_summary(bench, games, season),
    }


def build(season: int) -> dict:
    """Read the league (sql/analysis/league_*.sql, read-only) and build the payload. The bench query runs once per
    category season (cheap that way; one query over every season takes minutes)."""
    from fbb.db import read_query
    from fbb.owners import anonymize_teams
    seasons = read_query("league_seasons.sql")
    cat_seasons = [int(s) for s, t in zip(seasons.season, seasons.scoring_type) if t in CAT_FORMATS]
    bench = [read_query("league_bench_weeks.sql", season=s) for s in cat_seasons]
    bench = pd.concat([b for b in bench if len(b)], ignore_index=True) if any(len(b) for b in bench) else pd.DataFrame(
        columns=["season", "matchup_id", "matchup_period", "team_id", "opponent_id", "result", "games_left_on_bench",
                 "wins_with_bench", "losses_with_bench"])
    teams = anonymize_teams(read_query("league_teams.sql"))    # owner labels only, never ESPN team names
    return payload(seasons, teams, read_query("league_matchups.sql"),
                   read_query("league_categories.sql"), bench, season)
