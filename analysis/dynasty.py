"""Dynasty value: who is a franchise player you don't drop, and what dropping anyone else costs after this season.

One place for the rule, so every tool that suggests a drop agrees: the Roster tab (roster_report.py), Start/sit's pickups
(daily_lineup.py), Trade's drops (trade_values.py, trade_eval.py) and the long-term columns on Breakouts.

This is a dynasty league: up to 16 of 18 players carry over, rookies are drafted in the summer, and picks are traded. Most
drops are fine, and a dropped player can often be picked up again, but a small gain now shouldn't cost a player who matters
for years. Three tiers (the owner's, 2026-12-29):
    franchise players   never suggested as a drop or a spot to stream (franchise()). Two ways to be one: FRANCHISE_RANK or
              better by 5-year value above replacement (trade_eval), or on a roster in FRANCHISE_OWNED % of ESPN leagues. The
              second is for proven players whom a slump, age or a categories league's math undersells: Jaylen Brown is #114
              by our value in a slump, and on a roster in 99% of leagues. Somebody would trade for a player like that.
    trade pieces        anyone else with TRADE_PIECE or more future value: worth keeping, and maybe a trade later. They are
              never streamed or dropped for a one-week pickup, and any other move has to pay for them.
    the rest            free to drop or stream.
The first two came to 13.6 players a team on 2026-12-29. Teams kept 13.7 on average going into that season, so the line between
worth keeping and replaceable is about where the league draws it. (Neither threshold was set from that.)
Future value = value above replacement over the four seasons after this one. A move has to gain rate() categories a matchup
for every point of it given up, on top of its usual minimum (price()); the player added counts against it.
Prospects, PROSPECT_AGE or younger or with too few games to judge, are worth PROSPECT_VALUE at least while on a roster. The
aging curve gives an average path, on which the average prospect stays below replacement, but about 30% of
those below it now are above it two years on (2019-2024; aged 23 to 26 about 20%, 30 and over 3%). A free
agent gets no such minimum, or any young one would pay for dropping a prospect.

A free agent's future value counts for FREE_AGENT_CAP at most. Checked on past seasons (dynasty_backtest.py): the values hold up
for players on a roster, but a free agent promised more than that turned out worth no more than a rostered one promised about 1.5.
Eleven other managers have passed on him, which says something his box scores don't.

Where the price comes from: a point of future value is worth about 0.065 categories a matchup (all rosters on 2026-12-29) over
a 20-matchup season, 1.3 category wins. Swaps delivered about 55% of what they planned, so that takes a plan of 2.4. And a
dropped player often isn't gone: of 3,812 drops in this league since 2019-20, 58% were claimed by another team within four
weeks (59% since keepers began in 2022-23; sql/analysis/dropped_players.sql). 2.4 x 0.6 = DYNASTY_COST. It's spread over the matchups left, so a pickup has to
help more as the season runs out, and over HORIZON at most, because no pickup is counted on to help for longer.

Values come from the database as of the last refresh. Nothing here writes.
"""
from dataclasses import dataclass, field

FRANCHISE_RANK = 60                     # by 5-year value above replacement: about the best 5 players a team
FRANCHISE_OWNED = 70                    # percent of ESPN leagues that roster him
DYNASTY_COST = 1.4                      # category wins a move must plan over the matchups left per point of future value given up
HORIZON = 10                            # matchups a pickup is counted on to keep helping, at most
FREE_AGENT_CAP = 1.5                    # future value a free agent counts for, at most
PROSPECT_AGE = 22                       # this young, the average aging curve misses the upside
STASHES = 6                             # long-term free agents shown on Breakouts
TRADE_PIECE = 1.8                       # future value that makes a player worth keeping: a prospect's minimum
PROSPECT_VALUE = 1.8                    # future value a prospect has at least: 0.45 a season (2019-2023) x 4 seasons


@dataclass
class Values:
    """Long-term values by ESPN player id. rank: by 5-year value, 1 = best (no value: not in it); future: value after this
    season, prospects' minimum and free agents' cap included; owned: % of ESPN leagues that roster him; young: the prospects;
    left: matchups still to play (None: not known)."""
    rank: dict = field(default_factory=dict)
    future: dict = field(default_factory=dict)
    owned: dict = field(default_factory=dict)
    age: dict = field(default_factory=dict)
    people: dict = field(default_factory=dict)      # name, team, owner ... as in dashboard_trade_players.sql
    young: set = field(default_factory=set)
    left: int | None = None

    @property
    def rate(self):
        return rate(self.left)

    def franchise(self, i, owned=None):
        """owned: a fresher percentage than the database's, if the caller has one."""
        return franchise(self.rank.get(i), self.owned.get(i) if owned is None else owned)

    def piece(self, i, owned=None):
        return not self.franchise(i, owned) and self.future.get(i, 0.0) >= TRADE_PIECE

    def by_name(self, players):
        """{name: future value, inf for a franchise player} of (ESPN id, name) pairs: what a drop costs on top of this season's
        value (trade_eval.by_drop_cost)."""
        return {n: float("inf") if self.franchise(i) else self.future.get(i, 0.0) for i, n in players}


def franchise(rank, owned):
    return (rank is not None and rank <= FRANCHISE_RANK) or (owned or 0) >= FRANCHISE_OWNED


def rate(left=None):
    """Categories a matchup a move must gain per point of future value given up, with `left` matchups to play (this one and the
    playoffs included)."""
    return DYNASTY_COST / min(max(left or HORIZON, 1), HORIZON)


def price(future, drop, add=None, per_point=DYNASTY_COST / HORIZON):
    """The gain a move needs on top of its minimum: per_point (rate()) for each point of future value given up. future:
    player -> value after this season; add None: nobody is kept (streaming)."""
    return per_point * max(future.get(drop, 0.0) - future.get(add, 0.0), 0.0) if future else 0.0


def matchups_left(league):
    """Matchups still to play, this one and the playoffs included, from ESPN's league payload."""
    return max(len(league["settings"]["scheduleSettings"]["matchupPeriods"]) - int(league["status"]["currentMatchupPeriod"]) + 1, 1)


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
    NBA id; a free agent gets no minimum and FREE_AGENT_CAP at most."""
    out = {i: min(future.get(nba.get(i), 0.0), FREE_AGENT_CAP) for i in free}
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
    """The long-term side of the Breakouts tab: {"players": {id: {age, rank}} for the listed ids, "stash": the n free
    agents with the most 5-year value, whatever their next month looks like}. No values: a free agent's says little beyond
    FREE_AGENT_CAP."""
    info = lambda i: {"age": v.age.get(i), "rank": v.rank.get(i)}   # noqa: E731
    free = sorted((r, i) for i, r in v.rank.items() if v.people[i]["fantasy_team_id"] is None and v.people[i]["nba_team"])
    keep = ("nba_player_id", "player_name", "nba_team", "positions", "injury_status")
    return {"players": {str(i): info(i) for i in listed},
            "stash": [{"espn_player_id": i, **{k: v.people[i][k] for k in keep}, **info(i)} for _, i in free[:n]]}


def load(season, m=None):
    """Values from the database. m: a trade_eval.Model, if the caller has one (else trade_values.build_model, which raises
    StaleCache rather than fetching from stats.nba.com)."""
    from fbb.db import read_query
    from trade_eval import league_settings
    if m is None:
        import trade_values
        m = trade_values.build_model(season)
    v = values(m, read_query("dashboard_trade_players.sql", season=season))
    v.left = matchups_left(league_settings(season))
    return v


def try_load(season, m=None, load=load):
    """(Values, None), or (empty Values, why) when they can't be had: ESPN's live ownership still marks the best-known
    franchise players, so the lineup tools go on without the rest."""
    try:
        return load(season, m), None
    except Exception as e:                  # noqa: BLE001 (no database, an old ages cache, ...)
        return Values(), f"long-term values unavailable ({type(e).__name__}): only widely rostered players are protected"
