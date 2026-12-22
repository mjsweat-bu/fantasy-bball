"""Per-player trade values for the dashboard's Trade page, and the rest-of-season trade simulation.

The page does the trade math in the browser (the static site has no server), so this exports, for every
rostered player and every free agent who has played this season, the inputs trade_eval.py uses:

  talent   Model.talent: recency-weighted 3-season per-game line aged to now, as per-category z
  dynasty  Model.projection for this season + 4: per-category z per projected season and games_frac, so the
           page can compute value above replacement (trade_eval's VAR) for any set of build categories
  age, games share (Model.durability), ESPN's player rater, owner, positions, injury tag

  now      this season's per-category z (the Model's current-season pool, 5+ games), and the whole pool
           without names, so the page finds replacement level (players ranked 157-180) for any category set

Data: trade_eval.load_player_seasons: earlier seasons and ages from data/nba_player_seasons.csv, this season
from core.player_games (regular season, DNPs excluded). Never calls stats.nba.com while the cache covers the
earlier seasons. The Team fit pool (/api/zscores) counts DNP rows as games, so its z-scores can differ from
these by a hair; the Trade page uses these, to match trade_eval.
"""
import copy
from pathlib import Path

import numpy as np
import pandas as pd

import trade_eval as te

# trade_eval category -> dashboard label, in the dashboard's display order (types.ts CATS)
UI = {"PTS": "PTS", "REB": "REB", "AST": "AST", "FG3M": "3PM", "STL": "STL", "BLK": "BLK",
      "TOV": "TO", "FG": "FG%", "FT": "FT%"}
YEARS = 5


def zvec(zz, digits=4):
    """trade_eval.zrows output -> per-category z in UI order."""
    return [round(float(zz["z_" + c]), digits) for c in UI]


def player_entry(m, info, now):
    """One player's values. info: a dashboard_trade_players.sql row (dict)."""
    def num(v, d=3):
        return None if v is None or v != v else round(float(v), d)      # v != v: NaN

    pid = info.get("nba_player_id")
    pid = None if pid is None or pid != pid else int(pid)
    owner = info.get("fantasy_team_id")
    out = {
        "espn_player_id": int(info["espn_player_id"]), "nba_player_id": pid,
        "player_name": info["player_name"], "nba_team": info.get("nba_team"),
        "positions": [p for p in (info.get("positions") or "").split(",") if p],
        "fantasy_team_id": None if owner is None or owner != owner or int(owner) == 0 else int(owner),
        "injury_status": info.get("injury_status"), "espn_rating": num(info.get("espn_rating"), 2),
        "gp": 0, "age": None, "games_share": None, "gp_rate_3y": None,
        "now": None, "talent": None, "dynasty": None,
    }
    if pid is None:
        return out
    cur = m.line(pid, m.season)
    out["gp"] = int(cur.GP) if cur is not None else 0
    out["now"] = now.get(pid)
    talent, age = m.talent(pid)
    if talent is None:
        return out
    own, dur = m.durability(pid, age)
    out.update(age=int(age), games_share=num(dur), gp_rate_3y=num(own),
               talent=zvec(m.z(talent)))
    out["dynasty"] = [{"age": int(r["age"]), "g": num(r["games_frac"], 4), "z": zvec(r["z"])}
                      for r in m.projection(pid, YEARS)]
    return out


def season_z(m):
    """{nba id: this season's per-category z} for the Model's current-season pool (5+ games), the same
    rows trade_eval ranks for replacement level."""
    Z = m.Z[m.Z.season == m.season]
    return {int(pid): zvec(r) for pid, (_, r) in zip(Z.PLAYER_ID, Z.iterrows())}


def payload(m, players, season, ages_missing=0, games_through=None, roster_limit=None):
    """The /api/trade-values body. players: dashboard_trade_players.sql rows (DataFrame).
    pool: every player with 5+ games this season (per-category z, no names), so the page can find
    replacement level (players ranked 157-180) for any set of categories, exactly as trade_eval does."""
    rows = players.astype(object).where(players.notna(), None).to_dict("records")
    as_of = next((r["roster_as_of"] for r in rows if r.get("roster_as_of") is not None), None)
    now = season_z(m)
    return {
        "season": season, "years": [season + k for k in range(YEARS)], "cats": list(UI.values()),
        "pool_size": te.POOL, "roster_as_of": as_of, "games_through": games_through,
        "ages_missing": int(ages_missing), "roster_limit": roster_limit,
        "pool": list(now.values()),
        "players": [player_entry(m, r, now) for r in rows],
    }


class StaleCache(RuntimeError):
    """data/nba_player_seasons.csv doesn't cover the seasons the Model needs."""


def check_ages_cache(first, last, path=None):
    """Raise StaleCache unless the ages cache covers first..last, so the dashboard never falls through to
    trade_eval's stats.nba.com fetch (nba_api isn't a dashboard dependency, and CI may be blocked)."""
    path = Path(path or te.AGES_CSV)
    seasons = pd.read_csv(path, usecols=["season"]).season if path.exists() else pd.Series(dtype=int)
    if seasons.empty or seasons.min() > first or seasons.max() < last:
        have = f"{seasons.min()}-{seasons.max()}" if len(seasons) else "nothing"
        raise StaleCache(f"The ages cache needs a refresh (it covers {have}, the trade model needs {first}-{last}): "
                         "run `python analysis/trade_eval.py --refresh-ages ...` and commit data/nba_player_seasons.csv.")


def build_model(season, targets=None):
    """trade_eval.Model on fresh season lines (trade_eval.load_player_seasons: this season from
    core.player_games). Raises StaleCache instead of calling stats.nba.com when the cache is behind."""
    check_ages_cache(season - 8, season)
    m = te.Model(te.load_player_seasons(season - 8, season), season, targets or te.CATS)
    fast_lines(m)
    return m


def fast_lines(m):
    """Answer Model.line from a dict instead of filtering the whole frame on every call (same rows, ~20x
    faster over 500 players)."""
    rows = {}
    for i, (pid, s) in enumerate(zip(m.A.PLAYER_ID, m.A.season)):
        rows.setdefault((int(pid), int(s)), i)            # first match, like Model.line's iloc[0]
    cache = {}

    def line(pid, s):
        key = (int(pid), int(s))
        if key not in cache:
            i = rows.get(key)
            cache[key] = None if i is None else m.A.iloc[i]
        return cache[key]
    m.line = line


def build(season, m=None):
    from fbb.db import read_query, read_sql
    m = m or build_model(season)
    players = read_query("dashboard_trade_players.sql", season=season)
    played = read_sql(f"SELECT DISTINCT nba_player_id FROM core.player_games WHERE season = {int(season)} "
                      "AND season_type = 'Regular Season' AND minutes > 0").nba_player_id
    missing = set(played.astype(int)) - set(m.A[m.A.season == season].PLAYER_ID.astype(int))  # no age: left out
    last = read_sql(f"SELECT max(game_date) AS d FROM core.player_games WHERE season = {int(season)} "
                    "AND season_type = 'Regular Season'").d.iloc[0]
    league = read_sql(f"SELECT payload FROM raw.espn_league WHERE season = {int(season)} AND kind = 'league'").payload[0]
    return payload(m, players, season, len(missing), games_through=last, roster_limit=roster_limit(league))


def roster_limit(league):
    """Roster spots per team: every lineup slot in ESPN's settings (starters, bench, IR); 18 in this league."""
    return int(sum(league["settings"]["rosterSettings"]["lineupSlotCounts"].values()))


def roster_moves(n_before, n_out, n_in, limit):
    """(drops, pickups) a team needs after a trade, counting real roster spots (players the simulation
    can't use still fill one). Over the limit: drop down to it, so a team with open spots absorbs incoming
    players first. Fewer players than before: refill to the old count with free agents, as trade_eval does.
    n_out includes any drops already chosen. Same rule as trade.ts rosterMoves()."""
    after = n_before - n_out + n_in
    drops = max(after - limit, 0)
    return drops, max(n_before - (after - drops), 0)


# ---------------------------------------------------------------- rest-of-season simulation (live API only)
def team_cat_results(L, T, team):
    """[sims, remaining regular-season matchups, 9] category results (+1 win, 0 tie, -1 loss) for any team,
    the same comparison League.season_results makes for my team."""
    out = []
    for k in range(L.cur_mp, L.n_reg + 1):
        w = k - L.cur_mp
        for a_, b_ in L.schedule[k]:
            if team == a_:
                out.append(te.compare(T[a_][:, w], T[b_][:, w]))
            elif team == b_:
                out.append(te.compare(T[b_][:, w], T[a_][:, w]))
    return np.stack(out, 1)


def team_summary(L, res, T, team):
    """P(playoffs), P(title), expected final wins, expected category wins per week and per category."""
    s = L.summary(res, team)
    mc = team_cat_results(L, T, team)
    won = (mc > 0) + 0.5 * (mc == 0)
    return {"p_playoffs": s["P(playoffs)"], "p_title": s["P(title)"], "final_wins": s["final_wins"],
            "exp_cats_won": won.sum(-1).mean(),
            "cats": {UI[c]: won[..., j].mean() for j, c in enumerate(["PTS", "REB", "AST", "STL", "BLK", "FG3M",
                                                                        "TOV", "FG", "FT"])}}


def roster_after(L, base, team, out_names, in_names, mode, my_team):
    """A team's simulation inputs after a trade: base minus out_names plus in_names (valued for my_team's
    targets if team == my_team). Players the simulation can't use (no games this season, ...) are skipped."""
    ros = {k: v for k, v in base[team].items() if k not in out_names}
    for n in in_names:
        r = L.rosters[L.rosters.player_name == n]
        if len(r):
            p = L.player(r.iloc[0], mode == "form", team == my_team)
            if p:
                ros[p["name"]] = p
    return ros


def base_run(L, mode, sims):
    """The league as rosters stand: (simulation inputs, weekly totals, season results) for one mode."""
    L.skipped = []
    base = L.inputs(form_only=mode == "form")
    T0 = {t: L.sim_team(t, ps, sims)[0] for t, ps in base.items()}
    return base, T0, L.season_results(T0, sims), list(L.skipped)


def simulate_trade(L, give, get, partner, drops, sims, modes=("talent",), bases=None, limit=18):
    """As-is vs the trade for L.my_team and the partner, per mode ('talent' = projected talent, 'form' = this
    season only), following notebooks/trade_market.ipynb's simulate(). give / get / drops are player names.
    Roster spots are counted on the real rosters (roster_moves, `limit` spots per team): a side pushed over
    the limit drops its lowest lineup-value simulated players not just received (mine: `drops` first); a side
    left with fewer players than before adds the best free agents. Untouched teams reuse identical simulated
    weeks (common random numbers). bases: optional {(mode, sims): base_run(...)} cache, filled here, so
    trying another trade for the same team re-simulates only the two teams involved."""
    me, out = L.my_team, {}
    bases = {} if bases is None else bases
    size = L.rosters.groupby("team_id").size()
    extra_me, fill_me = roster_moves(int(size.get(me, 0)), len(give) + len(drops), len(get), limit)
    extra_p, fill_p = roster_moves(int(size.get(partner, 0)), len(get), len(give), limit)
    for mode in modes:
        if (mode, sims) not in bases:
            bases[(mode, sims)] = base_run(L, mode, sims)
        base, T0, res0, skipped = bases[(mode, sims)]
        L.skipped = list(skipped)
        mine = roster_after(L, base, me, set(give) | set(drops), get, mode, me)
        part = roster_after(L, base, partner, set(get), give, mode, me)
        dropped = {me: list(drops), partner: []}
        for t, ros, keep, n in ((me, mine, get, extra_me), (partner, part, give, extra_p)):
            for _ in range(n):                      # still over the limit: lowest lineup value not just received
                cands = [p for p in ros.values() if p["name"] not in keep]
                if not cands:
                    break
                d = min(cands, key=lambda p: p["val"])["name"]
                ros.pop(d)
                dropped[t].append(d)
        fas = iter(p for p in L.free_agents(form_only=mode == "form") if p["name"] not in get + give)
        added = {me: [], partner: []}
        for t, ros, n in ((me, mine, fill_me), (partner, part, fill_p)):
            for _ in range(n):
                p = next(fas, None)
                if p is None:
                    break
                ros[p["name"]] = p if t != me else {**p, "val": p["val_targets"]}
                added[t].append(p["name"])
        involved = set(L.rosters[L.rosters.team_id.isin([me, partner])].player_name)
        T = dict(T0)
        T[me] = L.sim_team(me, mine, sims)[0]
        T[partner] = L.sim_team(partner, part, sims)[0]
        res = L.season_results(T, sims)
        out[mode] = {
            "as_is": {"me": team_summary(L, res0, T0, me), "partner": team_summary(L, res0, T0, partner)},
            "trade": {"me": team_summary(L, res, T, me), "partner": team_summary(L, res, T, partner)},
            "dropped": {"me": dropped[me], "partner": dropped[partner]},
            "added": {"me": added[me], "partner": added[partner]},
            "left_out": sorted({f"{n} ({why})" for n, why in L.skipped if n in involved}),
        }
    return out


def with_targets(m, targets):
    """A shallow copy of a Model that values lineups for other target categories (the pool is unchanged)."""
    m2 = copy.copy(m)
    m2.targets = list(targets)
    return m2
