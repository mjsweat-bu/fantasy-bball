"""Roster report: is each player on a team worth his roster spot, and who would be better in it?

For the dashboard's Roster tab. Every player gets his value over five windows (last 10 games, season, last season,
career, projected) and a tag; the team gets a short list of moves.

How a move is judged. The next matchups that the served projections fully cover (up to 3 weeks) are planned day by day:
each day the best legal lineup from who has a game (lineup.best_starters), so a fourth guard's games that would sit on
the bench count for nothing. The totals against each week's opponent give a chance to win each category (normal
approximation), and their sum is expected category wins, averaged over the matchups by how much of each is left. A
swap's gain is that number with the free agent in the player's spot, minus as is, per matchup. It therefore depends on
the roster and the opponents, not on a player ranking.

Moves are picked one after another (plan()): the best swap first, then the best one given the first, so one free agent
is never the answer for five players. The league allows one add a day, so they fall on consecutive days, and streaming
starts on the day after them. Only free agents are suggested: a player on waivers can't play until his claim clears.

This is a dynasty league, so a drop is judged on more than the next three weeks:
    core     the top LONG_TERM_RANK by 5-year value above replacement are never dropped
    others   a move has to beat its usual minimum by DYNASTY_PRICE for every point of future value it gives up (price()).
             Future value (long_term()) is value above replacement over the four seasons after this one: his, minus the
             free agent's; streaming keeps nobody, so there it's all of his.
    young    on a roster, PROSPECT_AGE or younger counts for PROSPECT_VALUE at least (a free agent gets no such credit).
             The aging curve gives an average path, and the average prospect stays below replacement, but about 30% of
             those below it now are above it two years on (2019-2024; aged 23 to 26 about 20%, 30 and over 3%).
DYNASTY_PRICE is a break-even: a point of value is worth about 0.065 categories a matchup (all rosters on 2026-12-29),
about half a season is left to collect the gain, and swaps delivered about 55% of what they planned: 0.065 / 0.5 / 0.55.
It was set before the replay below was run with it. The replay was run twice: a review found that young free agents got the
prospects' minimum too, which was fixed; no threshold changed.

Tags (tag()), in order:
    Injured  on an IR slot: he doesn't use a roster spot
    Keep     long-term value (LONG_TERM_RANK by 5-year value above replacement, trade_eval), whatever this month says
    Swap     his swap is in the plan
    Stream   not in the plan, but rotating free agents through his spot gains STREAM_GAIN or more
    Hold     a free agent gains SWAP_GAIN or more in his spot, but not enough to pay for the future value: trade him instead
    Watch    with the plan done, his best swap still gains WATCH_GAIN or more, or his last 10 are SLUMP below his season
    Keep     everyone else
A long-term player in a slump is Watch, never Swap or Stream.

How far to trust it (analysis/roster_backtest.py, 192 team-weeks a season, the same advise()). Category wins per week
gained over holding, 95% interval; the gain thresholds were chosen on 2024-25:
                                        2024-25                  2025-26
    the swaps alone                     +0.16 [+0.09, +0.23]     +0.16 [+0.12, +0.21]
    swaps, then one streamed spot       +0.36 [+0.27, +0.44]     +0.30 [+0.22, +0.39]
    the same without the dynasty price  +0.41 [+0.32, +0.49]     +0.43 [+0.35, +0.52]
So the price costs 0.05 and 0.13 categories a week now. What it buys, as value above replacement the season after, per
swap (added minus dropped): +0.14 instead of +0.05 for 2024-25, -0.06 instead of -0.23 for 2025-26 (whose season after is
2026-27 so far). Fewer drops of anyone 22 or younger: 14% of swaps instead of 27%, and 9% instead of 22%. It doesn't catch
everybody: 18% of the players dropped in 2025-26 are clearly useful now (24% without it).
Expect less than the page plans: the swaps delivered 59% and 40% of their planned gain, swaps and streaming 83% and 54%.
Swapping by last-10 averages gained nothing clear in either season, and slumping players did not go on to play below their
projection, so a slump only ever makes a player Watch.

The engine (Outlook, category_odds, plan, advise) reads nothing itself, so the backtest and the tests use the
code the page uses. load() reads the database (read-only) and never ESPN.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import ndtr

import trade_eval as te
from fbb.league import SLOTS
from lineup import I, SHAPE
from trade_values import zvec

LINE = te.LINE
COUNTS = ["PTS", "REB", "AST", "STL", "BLK", "FG3M"]
CATS = te.SIM_CATS                      # PTS REB AST STL BLK FG3M TOV FG% FT% (compare()'s order)
COUNT_IX = [I[c] for c in COUNTS + ["TOV"]]
RATIO_IX = [(I["FGM"], I["FGA"]), (I["FTM"], I["FTA"])]
EMPTY = -10.0                           # 9-cat z of a line of zeros: what an empty lineup slot gives
BLOCKED = 1e6                           # cost of a slot a player can't fill
UI = dict(zip(CATS, ["PTS", "REB", "AST", "STL", "BLK", "3PM", "TO", "FG%", "FT%"]))

MAX_DAYS = 21                           # projections reach 21 days
MAX_MOVES = 3                           # length of the plan
SWAP_GAIN = 0.10                        # expected category wins per matchup a swap must add to be suggested
WATCH_GAIN = 0.05
STREAM_GAIN = 0.10
STREAM_PICK = 3                         # streaming gets the 3rd best free agent of the day, not the best: others want him too
SLUMP = 1.5                             # last 10 games this far (9-cat z) under his season = trending down
LONG_TERM_RANK = 120                    # by 5-year value above replacement
DYNASTY_PRICE = 0.25                    # extra gain a move needs per point of future value it gives up
PROSPECT_AGE = 22                       # this young, the average aging curve misses the upside
PROSPECT_VALUE = 1.8                    # future value a prospect has at least: 0.45 a season (2019-2023) x 4 seasons
LONG_TERM_FA = 60                       # free agents ranked with the rostered players (the rest have no long-term value)
CANDIDATES = 25                         # free agents tried in every spot
FA_MIN_P = 0.5                          # a free agent must be likelier than not to play


# what roster_backtest.py found, printed on the page
TESTED = {"note": "Replayed on the last two seasons: following this page's swaps and streaming won about 0.3 more categories "
                  "a week than standing pat (0.36 in 2024-25, 0.30 in 2025-26). Ignoring long-term value would have won about 0.4, "
                  "by giving up more players who were useful the year after. The gains shown here ran high: expect about half of "
                  "what a swap promises. The replay assumes nobody else takes the free agent first."}


# ---------------------------------------------------------------- the engine
@dataclass
class Week:
    """One matchup. days: the ones still to play; me / opp: totals so far [LINE]; opp_ids: the opponent's players;
    share: how much of it is still to play, its weight in an average over matchups."""
    period: int
    days: list
    opp_ids: list
    opp_team: int | None = None
    me: np.ndarray = field(default_factory=lambda: np.zeros(len(LINE)))
    opp: np.ndarray = field(default_factory=lambda: np.zeros(len(LINE)))
    share: float = 1.0


def at(ids, day):
    """A roster is a list of players, or a function day -> list once moves are dated."""
    return ids(day) if callable(ids) else ids


@dataclass
class Outlook:
    """What is known on the decision day. games: (player, day) -> (chance he plays, line if he does [LINE]);
    val: player -> 9-cat z, which ranks players for a lineup; elig: player -> lineup slots."""
    games: dict
    val: dict
    elig: dict
    weeks: list
    _day: dict = field(default_factory=dict)
    _part: dict = field(default_factory=dict)
    _opp: tuple | None = None

    def part(self, i, day):
        """One player's game: (row of the lineup problem, mean [LINE], variance [LINE + FG% + FT%]) of his start.
        The spread is lineup.draw's; the last two variances are of makes given attempts, for the ratio categories."""
        key = (i, day)
        if key not in self._part:
            p, m = self.games[key]
            var = np.zeros(len(LINE) + 2)
            var[:len(LINE)] = p * (m + m ** 2 / SHAPE) + p * (1 - p) * m ** 2
            for k, (mk, at) in enumerate((("FGM", "FGA"), ("FTM", "FTA"))):
                a = m[I[at]]
                pct = min(m[I[mk]] / a, 1.0) if a > 0 else 0.0
                var[len(LINE) + k] = p * a * pct * (1 - pct)
            e = self.elig.get(i, set())
            # +100: filling a slot comes first, as in lineup.best_starters. Then value above an empty slot x his chance
            # to play, so a point of value isn't outweighed by a few percent of availability
            worth = 100 + p * (self.val.get(i, EMPTY) - EMPTY)
            self._part[key] = np.array([-worth if s == "UT" or s in e else BLOCKED for s in SLOTS]), p * m, var
        return self._part[key]

    def starters(self, ids, day):
        """The day's planned starters: the best legal lineup by value, weighted by the chance to play."""
        ids = [i for i in ids if (i, day) in self.games and self.games[i, day][0] > 0]
        if not ids:
            return []
        cost = np.array([self.part(i, day)[0] for i in ids])
        r, c = linear_sum_assignment(cost)
        return [ids[a] for a, b in zip(r, c) if cost[a, b] < BLOCKED]

    def day_total(self, ids, day):
        """(mean [LINE], variance [LINE + 2]) of the day's planned lineup."""
        return self._total(frozenset([i for i in ids if (i, day) in self.games]), day)

    def _total(self, playing, day):
        key = (day, playing)
        if key not in self._day:
            on = [self.part(i, day) for i in self.starters(sorted(playing), day)]
            self._day[key] = (sum((x[1] for x in on), np.zeros(len(LINE))), sum((x[2] for x in on), np.zeros(len(LINE) + 2)))
        return self._day[key]

    def week_total(self, ids, week, start):
        days = [self.day_total(at(ids, d), d) for d in week.days]
        return (sum((m for m, _ in days), start), sum((v for _, v in days), np.zeros(len(LINE) + 2)))

    def opp_totals(self):
        """(mean [weeks, LINE], variance [weeks, LINE + 2]) of each week's opponent."""
        if self._opp is None:
            t = [self.week_total(w.opp_ids, w, w.opp) for w in self.weeks]
            self._opp = np.array([m for m, _ in t]), np.array([v for _, v in t])
        return self._opp

    def category_odds(self, ids):
        """[weeks, 9] chance to win each category (CATS order). ids: my players, or a function day -> players."""
        t = [self.week_total(ids, w, w.me) for w in self.weeks]
        return odds(np.array([m for m, _ in t]), np.array([v for _, v in t]), *self.opp_totals())

    def average(self, x):
        """x [weeks, ...] averaged over the matchups, each weighted by how much of it is left to play."""
        w = np.array([wk.share for wk in self.weeks])
        return np.tensordot(w / w.sum() if w.sum() > 0 else np.full(len(w), 1 / len(w)), x, axes=(0, 0))

    def score(self, ids):
        """Expected category wins per matchup."""
        return float(self.average(self.category_odds(ids).sum(-1))) if self.weeks else 0.0

    def scores_with(self, ids, drop, adds, start=None):
        """[score with a in drop's place from day `start` on, for a in adds], reusing every day a doesn't play."""
        if not self.weeks:
            return np.zeros(len(adds))
        n, k = len(adds), len(self.weeks)
        mean, var = np.zeros((k, n, len(LINE))), np.zeros((k, n, len(LINE) + 2))
        swapped = lambda d: start is None or d >= start
        rest = lambda d: [i for i in at(ids, d) if i != drop] if swapped(d) else at(ids, d)
        for w, wk in enumerate(self.weeks):
            mean[w], var[w] = self.week_total(rest, wk, wk.me)
            for d in filter(swapped, wk.days):
                on = frozenset([i for i in rest(d) if (i, d) in self.games])
                m1, v1 = self._total(on, d)
                for j, a in enumerate(adds):
                    if (a, d) in self.games:
                        m2, v2 = self._total(on | {a}, d)
                        mean[w, j] += m2 - m1
                        var[w, j] += v2 - v1
        m, v = self.opp_totals()
        return self.average(odds(mean, var, m[:, None], v[:, None]).sum(-1))

    @property
    def days(self):
        return [d for w in self.weeks for d in w.days]


def odds(a, va, b, vb):
    """[..., 9] chance that totals a beat totals b in each category (CATS order), from means [..., LINE] and variances
    [..., LINE + 2]: normal margins, ratios with the makes' variance over the expected attempts."""
    n, t = len(COUNTS), len(LINE)
    b, vb = np.broadcast_to(b, a.shape), np.broadcast_to(vb, va.shape)
    diff, var = np.zeros(a.shape[:-1] + (len(CATS),)), np.zeros(a.shape[:-1] + (len(CATS),))
    diff[..., :n + 1], var[..., :n + 1] = (a - b)[..., COUNT_IX], (va + vb)[..., COUNT_IX]
    diff[..., n] *= -1                                                           # turnovers: fewer wins
    for k, (mk, at) in enumerate(RATIO_IX):
        na, nb = np.maximum(a[..., at], 1e-9), np.maximum(b[..., at], 1e-9)
        diff[..., n + 1 + k] = a[..., mk] / na - b[..., mk] / nb
        var[..., n + 1 + k] = va[..., t + k] / na ** 2 + vb[..., t + k] / nb ** 2
    sd = np.sqrt(np.maximum(var, 0))
    return np.where(sd > 1e-9, ndtr(diff / np.maximum(sd, 1e-9)), (np.sign(diff) + 1) / 2)


def candidates(o, free_agents, n=CANDIDATES):
    """The n free agents likely to help somebody: most projected value over the window, above an empty spot."""
    worth = {}
    for i in free_agents:
        ps = [o.games[i, d][0] for d in o.days if (i, d) in o.games]
        if ps and max(ps) >= FA_MIN_P and i in o.val:
            worth[i] = sum(ps) * (o.val[i] - EMPTY)
    return sorted(worth, key=lambda i: (-worth[i], i))[:n]


def swaps(o, ids, drops, adds, start=None):
    """{player: [(gain per matchup, free agent), ...] best first} for each droppable player, swapped on day `start`."""
    base = o.score(ids)
    return {d: sorted(((float(x) - base, a) for x, a in zip(o.scores_with(ids, d, adds, start), adds)),
                      key=lambda t: (-t[0], t[1])) for d in drops}


def moved(ids, moves):
    """The roster by day once each (drop, add, gain, day) is made on its day."""
    def on(day):
        now = list(at(ids, day))
        for drop, add, _, start in moves:
            if start is None or day >= start:
                now = [i for i in now if i != drop] + [add]
        return now
    return on


def price(future, drop, add=None):
    """The gain a move needs on top of its minimum: DYNASTY_PRICE per point of future value given up. future: player ->
    value after this season (long_term()); add None: nobody is kept (streaming)."""
    return DYNASTY_PRICE * max(future.get(drop, 0.0) - future.get(add, 0.0), 0.0) if future else 0.0


def plan(o, ids, drops, adds, days, min_gain=SWAP_GAIN, max_moves=MAX_MOVES, first=None, future=None):
    """[(drop, add, gain, day)]: the best swap on days[0], then the best given that one on days[1] (the league allows one
    add a day), while a move gains min_gain or more after its dynasty price. first: swaps() for the first move, when the
    caller has it."""
    drops, adds, moves = list(drops), list(adds), []
    while len(moves) < min(max_moves, len(days)) and drops and adds:
        day = days[len(moves)]
        table = first if first is not None and not moves else swaps(o, moved(ids, moves), drops, adds, day)
        net, gain, add, drop = max(((g - price(future, d, a), g, a, d) for d, t in table.items() for g, a in t),
                                   key=lambda x: (x[0], x[1], -x[3], -x[2]))
        if net < min_gain:
            break
        moves.append((drop, add, gain, day))
        drops.remove(drop); adds.remove(add)
    return moves


def stream_picks(o, ids, drop, free_agents, days, pick=STREAM_PICK):
    """{day: free agent} for drop's spot: each of `days` the pick-th best free agent who would start next to the others.
    Whoever was added last stays on a day without a useful pick, so it's at most one add a day."""
    out, held = {}, None
    for d in days:
        rest = [i for i in at(ids, d) if i != drop]
        pool = sorted((i for i in free_agents if (i, d) in o.games and o.games[i, d][0] >= FA_MIN_P and i in o.val),
                      key=lambda i: (-o.val[i], i))
        good = []
        for i in pool[:CANDIDATES]:
            if i in o.starters(rest + [i], d):
                good.append(i)
                if len(good) == pick:
                    break
        held = good[-1] if good else held
        if held is not None:
            out[d] = held
    return out


def streamed(ids, drop, picks):
    """The roster by day with picks in drop's spot; he stays until the first one."""
    return lambda d: [i for i in at(ids, d) if i != drop] + [picks[d]] if d in picks else at(ids, d)


def best_stream(o, ids, drops, free_agents, days, pick=STREAM_PICK, future=None):
    """{"drop", "gain" (per matchup), "net" (after its dynasty price), "adds", "picks"} for the spot that gains most, net,
    from rotating free agents, or None."""
    base, best = o.score(ids), None
    for drop in drops if days else []:
        picks = stream_picks(o, ids, drop, free_agents, days, pick)
        gain = o.score(streamed(ids, drop, picks)) - base
        net = gain - price(future, drop)
        if picks and (best is None or (net, -drop) > (best["net"], -best["drop"])):
            who = list(picks.values())
            best = {"drop": drop, "gain": gain, "net": net, "adds": sum(a != b for a, b in zip([None] + who, who)), "picks": picks}
    return best


def advise(o, ids, drops, free_agents, days, first=None, future=None):
    """The page's whole advice, which is also what the backtest replays: (moves, stream or None). Swaps first, one a
    day from days[0]; then, on the days after them, one spot to stream if that gains STREAM_GAIN or more. Both after the dynasty price (future)."""
    moves = plan(o, ids, drops, candidates(o, free_agents), days, first=first, future=future)
    gone, taken = {m[0] for m in moves}, {m[1] for m in moves}
    s = best_stream(o, moved(ids, moves), [d for d in drops if d not in gone], [i for i in free_agents if i not in taken],
                    days[len(moves):], future=future)
    return moves, s if s and s["net"] >= STREAM_GAIN else None


def tag(slot, long_term, in_plan, stream, best_gain, trend, held=False):
    """(tag, reason key). stream: is his spot the one to stream; trend: last 10 minus season, 9-cat z (None when he hasn't
    played enough); held: only his future value stands between him and a swap."""
    slump = trend is not None and trend <= -SLUMP
    if slot == "IR":
        return "Injured", "ir"
    if long_term:
        return ("Watch", "slump_long_term") if slump else ("Keep", "long_term")
    if in_plan:
        return "Swap", "swap"
    if stream:
        return "Stream", "stream"
    if held:
        return "Hold", "dynasty"
    if best_gain is not None and best_gain >= WATCH_GAIN:
        return "Watch", "replaceable"
    if slump:
        return "Watch", "slump"
    return "Keep", "best_option"


# ---------------------------------------------------------------- long-term value
def long_term(m, nba_ids, years=5):
    """({nba id: rank by 5-year value above replacement}, {nba id: future value, the same without this season}, {prospects}),
    from trade_eval's dynasty value. Players with no value are left out of the ranks. Prospects are PROSPECT_AGE or younger,
    or have too few games to judge and aren't known to be older."""
    v, future, young = {}, {}, set()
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
        if age is None or age <= PROSPECT_AGE:
            young.add(pid)
    return {p: k + 1 for k, p in enumerate(sorted(v, key=lambda p: (-v[p], p)))}, future, young


def future_values(rostered, free, nba, future, young):
    """{espn id: future value} for price(). A rostered prospect has PROSPECT_VALUE at least, and so has a stash without an
    NBA id. Free agents get no minimum, or any young one would pay for dropping a prospect."""
    out = {i: future.get(nba.get(i), 0.0) for i in free}
    for i in rostered:
        x = future.get(nba.get(i), 0.0)
        out[i] = max(x, PROSPECT_VALUE) if nba.get(i) is None or nba[i] in young else x
    return out


# ---------------------------------------------------------------- the page
FORM_COLS = {"PTS": "pts", "REB": "reb", "AST": "ast", "STL": "stl", "BLK": "blk", "FG3M": "fg3m", "TOV": "tov",
             "FGM": "fgm", "FGA": "fga", "FTM": "ftm", "FTA": "fta"}
UNAVAILABLE = {"OUT", "INJURY_RESERVE", "SUSPENSION"}
RECENT = 7                              # a free agent's last game: within this many days of the newest one
TREND_GP = 15                           # games before last 10 vs season says anything
SIMILAR = 3                             # lookalikes shown per player, free agents and other teams each


def windows(m, info, proj_line):
    """The five values of one player, each {"z9", "z" (dashboard category order), "gp"} or None, all on this season's
    scale (trade_eval's top-156 pool), so they compare across the row. career: seasons in the ages cache (2018-19 on),
    weighted by games."""
    def value(line, gp):
        if line is None or any(line[c] is None or line[c] != line[c] for c in LINE):
            return None
        zz = m.z(pd.Series({c: float(line[c]) for c in LINE}))
        return {"z9": round(float(zz["z9"]), 2), "z": zvec(zz, 2), "gp": None if gp is None else int(gp)}

    out = {"last10": value({c: info.get("l10_" + k) for c, k in FORM_COLS.items()}, info.get("l10_gp") or 0),
           "season": value({c: info.get(k) for c, k in FORM_COLS.items()}, info.get("gp") or 0),
           "last_season": None, "career": None,
           "proj": None if proj_line is None else value(dict(zip(LINE, proj_line)), None)}
    pid = info.get("nba_player_id")
    if pid is not None and pid == pid:
        past = [r for r in (m.line(int(pid), s) for s in range(int(m.A.season.min()), m.season + 1)) if r is not None]
        last = m.line(int(pid), m.season - 1)
        out["last_season"] = None if last is None else value(last, last.GP)
        if past:
            gp = sum(r.GP for r in past)
            out["career"] = {**value({c: sum(r[c] * r.GP for r in past) / gp for c in LINE}, gp),
                             "since": int(min(r.season for r in past))}
    return out


def projected_games(rows, injuries, today, ir=(), done=()):
    """({(espn id, date): (chance he plays, line)}, {espn id: mean line}) from the served projection rows. injuries:
    espn id -> tag (fbb.ml.projections.p_play_days); ir: ids on an IR slot, who can't play; done: (date, NBA team)
    already in the box scores, whose stats are in the matchup totals."""
    from fbb.league import PLAY_PROB
    from fbb.ml.projections import p_play_days
    from lineup import model_line

    games, lines = {}, {}
    for r in rows.to_dict("records"):
        day, i = r["game_date"], int(r["espn_player_id"])
        if day < today or (day, r["team"]) in done:
            continue
        line = model_line(r)
        now, later = p_play_days(r["p_play"], injuries.get(i), PLAY_PROB, 1.0, minutes=r.get("minutes"))
        games[i, day] = (0.0 if i in ir else now if day == today else later, line)
        lines.setdefault(i, []).append(line)
    return games, {i: np.mean(v, 0) for i, v in lines.items()}


def matchups(weeks, team, last_projected, opp_players, today):
    """The team's Weeks from today on that the projections cover to the end (at least the first, cut short if need be), 3
    at most."""
    stat = {c: {"FG3M": "3PM", "TOV": "TO"}.get(c, c) for c in LINE}
    so_far = {(r.team_id, r.matchup_period): np.array([float((r.stats or {}).get(stat[c]) or 0) for c in LINE])
              for r in weeks.itertuples()}
    out = []
    for r in weeks[weeks.team_id == team].sort_values("matchup_period").itertuples():
        if out and (r.last_day > last_projected or len(out) == 3):
            break
        days = [d.date() for d in pd.date_range(max(r.first_day, today), min(r.last_day, last_projected))]
        opp = int(r.opp_team_id)
        out.append(Week(int(r.matchup_period), days, opp_players.get(opp, []), opp,
                        so_far[team, r.matchup_period], so_far.get((opp, r.matchup_period), np.zeros(len(LINE))),
                        len(days) / ((r.last_day - r.first_day).days + 1)))
    return out


def shared(m, players, rows, today, done=()):
    """What every team's report reads, computed once: projected games, values, long-term ranks, lookalikes."""
    import similar_players
    recs = {int(r["espn_player_id"]): r for r in players.astype(object).where(players.notna(), None).to_dict("records")}
    ir = {i for i, r in recs.items() if r["lineup_slot"] == "IR"}
    games, lines = projected_games(rows, {i: r["injury_status"] for i, r in recs.items()}, today, ir, done)
    val = {i: float(m.z(pd.Series(dict(zip(LINE, x))))["z9"]) for i, x in lines.items() if i in recs}
    newest = max((r["last_game"] for r in recs.values() if r["last_game"]), default=today)
    free = sorted(i for i, r in recs.items() if r["fantasy_team_id"] is None and i in val and r["nba_team"]
                  and r["injury_status"] not in UNAVAILABLE and r["roster_status"] in ("FREEAGENT", "WAIVERS")
                  and r["last_game"] and (newest - r["last_game"]).days <= RECENT)
    nba = {i: int(r["nba_player_id"]) for i, r in recs.items() if r["nba_player_id"] is not None}
    rostered, best_free = [i for i, r in recs.items() if r["fantasy_team_id"] is not None], sorted(free, key=lambda i: -val[i])[:LONG_TERM_FA]
    ranked = rostered + best_free
    ranks, future, young = long_term(m, [nba[i] for i in ranked if i in nba])
    return {"recs": recs, "games": games, "lines": lines, "val": val, "free": free, "last": max((d for _, d in games), default=today),
            "elig": {i: set((r["positions"] or "").split(",")) - {""} for i, r in recs.items()},
            "today": today, "ranks": {i: ranks[n] for i, n in nba.items() if n in ranks},
            "future": future_values(rostered, best_free, nba, future, young),
            "young": {i for i in ranked if i not in nba or nba[i] in young},
            "similar": similar_players.payload(rows)["players"]}


def report(S, m, weeks, team, spots=16, now=None):
    """One team's page: {matchups, odds, players, moves, stream, people}. spots: roster spots without the IR ones; now:
    once today's first game has tipped (S["first_tip"]), adds count from tomorrow, as in daily_lineup."""
    recs, val, free, future = S["recs"], S["val"], S["free"], S["future"]
    rostered = {}
    for i, r in recs.items():
        if r["fantasy_team_id"] is not None and r["lineup_slot"] != "IR":
            rostered.setdefault(int(r["fantasy_team_id"]), []).append(i)
    everyone = [i for i, r in recs.items() if r["fantasy_team_id"] is not None and int(r["fantasy_team_id"]) == team]
    mine = rostered.get(team, [])
    o = Outlook(S["games"], val, S["elig"], matchups(weeks, team, S["last"], rostered, S["today"]))
    long_term = {i for i in everyone if S["ranks"].get(i, 10 ** 6) <= LONG_TERM_RANK}
    open_spots = [-k for k in range(1, max(spots - len(mine), 0) + 1)]                  # a "player" with no games
    ids, drops = mine + open_spots, [i for i in mine if i not in long_term] + open_spots

    tipped = now is not None and S.get("first_tip") is not None and now >= S["first_tip"]
    days = [d for d in o.days if d > S["today"] or not tipped]                          # one add on each of these
    ready = [i for i in free if recs[i]["roster_status"] == "FREEAGENT"]                # a waiver claim takes days
    adds = candidates(o, ready) if days else []
    table = swaps(o, ids, ids, adds, days[0]) if adds else {}
    moves, stream = advise(o, ids, drops, ready, days, first={d: table[d] for d in drops}, future=future) if adds else ([], None)
    after, left = moved(ids, moves), days[len(moves):]
    gone, taken = {m_[0] for m_ in moves}, {m_[1] for m_ in moves}
    # what is still on offer once the plan is done: one good free agent must not put the whole roster on watch
    next_adds = [a for a in adds if a not in taken]
    later = swaps(o, after, [i for i in mine if i not in gone], next_adds, left[0]) if next_adds and left else {}

    base = o.average(o.category_odds(ids)) if o.weeks else None
    players, people = [], set()
    for i in everyone:
        r = recs[i]
        w = windows(m, r, S["lines"].get(i))
        trend = (round(w["last10"]["z9"] - w["season"]["z9"], 2)
                 if w["last10"] and w["season"] and (r["gp"] or 0) >= TREND_GP else None)
        opts = []
        for gain, a in table.get(i, [])[:3]:
            d = o.average(o.category_odds(moved(ids, [(i, a, gain, days[0])]))) - base
            opts.append({"id": a, "gain": gain, "cats": {UI[c]: x for c, x in zip(CATS, d)}})
        alts = later.get(i) or []
        held = any(g >= SWAP_GAIN for g, _ in alts) and not any(g - price(future, i, a) >= SWAP_GAIN for g, a in alts)
        t, why = tag(r["lineup_slot"], i in long_term, i in gone, bool(stream) and stream["drop"] == i,
                     alts[0][0] if alts else None, trend, held)
        if not o.weeks and why == "best_option":
            why = "no_matchup"                          # nothing was compared, so don't say he won a comparison
        like = [(j, x) for j, x in S["similar"].get(str(i), {}).get("like", []) if j in recs]
        fa = [(j, x) for j, x in like if j in set(free)][:SIMILAR]
        fa_gain = o.scores_with(ids, i, [j for j, _ in fa], days[0]) - o.score(ids) if fa and days and i in mine else [None] * len(fa)
        others = [(j, x) for j, x in like if recs[j]["fantasy_team_id"] is not None and int(recs[j]["fantasy_team_id"]) != team][:SIMILAR]
        on = [d for d in o.days if (i, d) in S["games"]]
        players.append({
            "id": i, "slot": r["lineup_slot"], "tag": t, "why": why, "windows": w, "trend": trend, "l10_from": r["l10_from"],
            "minutes": r["minutes"], "l10_minutes": r["l10_minutes"], "long_term_rank": S["ranks"].get(i), "future": future.get(i, 0.0), "prospect": i in S["young"],
            "games": len(on), "starts": sum(i in o.starters(ids, d) for d in on),
            "options": opts,
            "best": next(({"id": a, "gain": g} for d, a, g, _ in moves if d == i),
                         {"id": later[i][0][1], "gain": later[i][0][0]} if later.get(i) else None),
            "similar_free": [{"id": j, "match": x, "gain": g} for (j, x), g in zip(fa, fa_gain)],
            "similar_owned": [{"id": j, "match": x} for j, x in others],
        })
        people |= {i} | {x["id"] for x in opts} | {j for j, _ in fa + others}
    people |= {p["best"]["id"] for p in players if p["best"]}
    people |= (gone | taken) - set(open_spots)
    if stream:
        picks = list(stream["picks"].items())[:7]
        people |= {i for _, i in picks} | {stream["drop"]} - set(open_spots)
        stream = {**stream, "future": -future.get(stream["drop"], 0.0), "drop": stream["drop"] if stream["drop"] > 0 else None, "picks": [{"date": d, "id": i} for d, i in picks]}
    order = {"Swap": 0, "Stream": 1, "Hold": 2, "Watch": 3, "Keep": 4, "Injured": 5}
    players.sort(key=lambda p: (order[p["tag"]], (p["windows"]["proj"] or {"z9": -99})["z9"]))
    keep = ("nba_player_id", "player_name", "nba_team", "positions", "fantasy_team_id", "injury_status", "roster_status")
    return {
        "team": team,
        "matchups": [{"period": w.period, "opp_team": w.opp_team, "first_day": w.days[0], "last_day": w.days[-1]} for w in o.weeks],
        "odds": None if base is None else {
            "cats": float(base.sum()), "cats_after": o.score(after),
            "now": {UI[c]: x for c, x in zip(CATS, base)},
            "after": {UI[c]: x for c, x in zip(CATS, o.average(o.category_odds(after)))}},
        "players": players,
        "moves": [{"drop": d if d > 0 else None, "add": a, "gain": g, "date": day,
                   "future": future.get(a, 0.0) - future.get(d, 0.0)} for d, a, g, day in moves],
        "stream": stream,
        "people": {str(i): {k: recs[i][k] for k in keep} | {"value": val.get(i)} for i in sorted(people)},
    }


def load(season, today, proj, m):
    """(shared inputs, weeks frame, roster spots without IR, roster_as_of) from the database, for report()."""
    from fbb.db import read_query, read_sql
    players = read_query("roster_report_players.sql", season=season)
    weeks = read_query("roster_report_weeks.sql", season=season, today=today.isoformat())
    done = read_sql(f"SELECT DISTINCT game_date, team FROM core.player_games WHERE season = {int(season)} "
                    f"AND game_date >= '{today.isoformat()}'")
    league = read_sql(f"SELECT payload FROM raw.espn_league WHERE season = {int(season)} AND kind = 'league'").payload[0]
    tips = read_query("roster_report_tips.sql", season=season, today=today.isoformat())
    as_of = players.roster_as_of.dropna().max()
    # under way at the refresh: part of its stats may be in the matchup totals already, so its projection isn't added
    live = {(today, r.team) for r in tips.itertuples() if r.tip <= as_of}
    rows = pd.DataFrame(proj.rows)
    rows = rows[rows.game_date >= today]
    S = shared(m, players, rows, today, set(zip(done.game_date, done.team)) | live)
    S["first_tip"] = tips.tip.min() if len(tips) else None
    ir = int(league["settings"]["rosterSettings"]["lineupSlotCounts"].get("13", 0))      # 13 = ESPN's IR slot
    return S, weeks, te.roster_limit(league) - ir, as_of


def settings():
    """The thresholds behind the tags, for the page's notes."""
    return {"swap": SWAP_GAIN, "watch": WATCH_GAIN, "stream": STREAM_GAIN, "slump": SLUMP, "stream_pick": STREAM_PICK,
            "long_term_rank": LONG_TERM_RANK, "dynasty_price": DYNASTY_PRICE, "prospect_age": PROSPECT_AGE}
