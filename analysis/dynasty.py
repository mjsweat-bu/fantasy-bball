"""Dynasty value: who is a staple you don't drop, and what dropping anyone else costs after this season.

One place for the rule, so every tool that suggests a drop agrees: the Roster tab (roster_report.py), Start/sit's pickups
(daily_lineup.py), Trade's drops (trade_values.py, trade_eval.py) and the long-term columns on Breakouts.

This is a dynasty league: rosters carry over. Most drops are fine, and a dropped player can often be picked up again, but
a small gain now shouldn't cost a player who matters for years:
    staples   never suggested as a drop or a spot to stream (staple()). Two ways to be one: STAPLE_RANK or better by
              5-year value above replacement (trade_eval), or on a roster in STAPLE_OWNED % of ESPN leagues. The second is
              for players everybody knows are good, whom a slump or a categories league's math undersells: Jaylen Brown is
              #114 by our value in a slump, and on a roster in 99% of leagues. Somebody would trade for a player like that.
    others    can go, but a move has to gain DYNASTY_PRICE categories a matchup for every point of future value it gives
              up, on top of its usual minimum (price()). Future value = value above replacement over the four seasons after
              this one; the player added counts against it.
    prospects PROSPECT_AGE or younger, or too few games to judge: worth PROSPECT_VALUE at least while on a roster. The
              aging curve gives an average path, on which the average prospect stays below replacement, but about 30% of
              those below it now are above it two years on (2019-2024; aged 23 to 26 about 20%, 30 and over 3%). A free
              agent gets no such minimum, or any young one would pay for dropping a prospect.

Where DYNASTY_PRICE comes from: a point of value is worth about 0.065 categories a matchup (all rosters on 2026-12-29),
about half a season is left to collect the gain, and swaps delivered about 55% of what they planned: 0.065 / 0.5 / 0.55 =
0.25 if a dropped player were gone for good. He often isn't: of 3,812 drops in this league since 2019-20, 58% were claimed
by another team within four weeks (sql/analysis/dropped_players.sql). So 0.25 x 0.6.

Values come from the database as of the last refresh. Nothing here writes.
"""
from dataclasses import dataclass, field

STAPLE_RANK = 120                       # by 5-year value above replacement: about the best 10 players a team
STAPLE_OWNED = 70                       # percent of ESPN leagues that roster him
DYNASTY_PRICE = 0.15                    # extra categories a matchup a move must gain per point of future value given up
PROSPECT_AGE = 22                       # this young, the average aging curve misses the upside
STASHES = 6                             # long-term free agents shown on Breakouts
PROSPECT_VALUE = 1.8                    # future value a prospect has at least: 0.45 a season (2019-2023) x 4 seasons


@dataclass
class Values:
    """Long-term values by ESPN player id. rank: by 5-year value, 1 = best (no value: not in it); future: value after this
    season, prospects' minimum included; owned: % of ESPN leagues that roster him; young: the prospects."""
    rank: dict = field(default_factory=dict)
    future: dict = field(default_factory=dict)
    owned: dict = field(default_factory=dict)
    age: dict = field(default_factory=dict)
    people: dict = field(default_factory=dict)      # name, team, owner ... as in dashboard_trade_players.sql
    young: set = field(default_factory=set)

    def staple(self, i, owned=None):
        """owned: a fresher percentage than the database's, if the caller has one."""
        return staple(self.rank.get(i), self.owned.get(i) if owned is None else owned)

    def by_name(self, players):
        """{name: future value, inf for a staple} of (ESPN id, name) pairs: what a drop costs on top of this season's
        value (trade_eval.by_drop_cost)."""
        return {n: float("inf") if self.staple(i) else self.future.get(i, 0.0) for i, n in players}


def staple(rank, owned):
    return (rank is not None and rank <= STAPLE_RANK) or (owned or 0) >= STAPLE_OWNED


def price(future, drop, add=None):
    """The gain a move needs on top of its minimum: DYNASTY_PRICE per point of future value given up. future: player ->
    value after this season; add None: nobody is kept (streaming)."""
    return DYNASTY_PRICE * max(future.get(drop, 0.0) - future.get(add, 0.0), 0.0) if future else 0.0


def long_term(m, nba_ids, years=5):
    """({nba id: rank by 5-year value above replacement}, {nba id: future value, the same without this season}, {prospects},
    {nba id: age}), from trade_eval.Model m. Players with no value are left out of the ranks. Prospects are PROSPECT_AGE or
    younger, or have too few games to judge and aren't known to be older."""
    v, future, young, ages = {}, {}, set(), {}
    for pid in map(int, nba_ids):
        talent, age = m.talent(pid)
        if talent is None:
            seen = m.A[m.A.PLAYER_ID == pid]
            last = None if seen.empty else seen.loc[seen.season.idxmax()]
            age = None if last is None else int(last.AGE) + m.season - int(last.season)
        rows = [] if talent is None else m.dynasty(pid, "", "", years)
        if sum(r["VAR9"] for r in rows) > 0:
            v[pid] = sum(r["VAR9"] for r in rows)
        future[pid] = float(sum(r["VAR9"] for r in rows[1:]))
        ages[pid] = None if age is None else int(age)
        if age is None or age <= PROSPECT_AGE:
            young.add(pid)
    return {p: k + 1 for k, p in enumerate(sorted(v, key=lambda p: (-v[p], p)))}, future, young, ages


def future_values(rostered, free, nba, future, young):
    """{espn id: future value} for price(). A rostered prospect has PROSPECT_VALUE at least, and so has a stash without an
    NBA id; free agents get no minimum."""
    out = {i: future.get(nba.get(i), 0.0) for i in free}
    for i in rostered:
        x = future.get(nba.get(i), 0.0)
        out[i] = max(x, PROSPECT_VALUE) if nba.get(i) is None or nba[i] in young else x
    return out


def values(m, players):
    """Values of everybody in `players` (dashboard_trade_players.sql rows: on a roster, or played this season)."""
    recs = players.astype(object).where(players.notna(), None).to_dict("records")
    nba = {int(r["espn_player_id"]): int(r["nba_player_id"]) for r in recs if r["nba_player_id"] is not None}
    rostered = [int(r["espn_player_id"]) for r in recs if r["fantasy_team_id"] is not None]
    free = [int(r["espn_player_id"]) for r in recs if r["fantasy_team_id"] is None]
    ranks, future, young, ages = long_term(m, nba.values())
    return Values({i: ranks[n] for i, n in nba.items() if n in ranks},
                  future_values(rostered, free, nba, future, young),
                  {int(r["espn_player_id"]): float(r["pct_owned"]) for r in recs if r["pct_owned"] is not None},
                  {i: ages[n] for i, n in nba.items()},
                  {int(r["espn_player_id"]): r for r in recs},
                  {i for i in rostered + free if i not in nba or nba[i] in young})


def outlook(v, listed, n=STASHES):
    """The long-term side of the Breakouts tab: {"players": {id: {age, rank, future}} for the listed ids, "stash": the n free
    agents with the most 5-year value, whatever their next month looks like}."""
    info = lambda i: {"age": v.age.get(i), "rank": v.rank.get(i), "future": round(v.future.get(i, 0.0), 1)}   # noqa: E731
    free = sorted((r, i) for i, r in v.rank.items() if v.people[i]["fantasy_team_id"] is None and v.people[i]["nba_team"])
    keep = ("nba_player_id", "player_name", "nba_team", "positions", "injury_status")
    return {"players": {str(i): info(i) for i in listed}, "staple_rank": STAPLE_RANK,
            "stash": [{"espn_player_id": i, **{k: v.people[i][k] for k in keep}, **info(i)} for _, i in free[:n]]}


def load(season, m=None):
    """Values from the database. m: a trade_eval.Model, if the caller has one (else trade_values.build_model, which raises
    StaleCache rather than fetching from stats.nba.com)."""
    from fbb.db import read_query
    if m is None:
        import trade_values
        m = trade_values.build_model(season)
    return values(m, read_query("dashboard_trade_players.sql", season=season))


def try_load(season, m=None, load=load):
    """(Values, None), or (empty Values, why) when they can't be had: ESPN's live ownership still marks the best-known
    staples, so the lineup tools go on without the rest."""
    try:
        return load(season, m), None
    except Exception as e:                  # noqa: BLE001 (no database, an old ages cache, ...)
        return Values(), f"long-term values unavailable ({type(e).__name__}): only widely rostered players are protected"
