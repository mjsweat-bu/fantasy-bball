"""Do the long-term values hold up? Past seasons replayed for analysis/dynasty.py.

    python analysis/dynasty_backtest.py          # a few minutes, prints

One row = a player on one of four dates a season since 2021-22 (the first with box scores): everybody on a roster that day, and every
free agent who played in the last week and averages MIN_MINUTES or more. The long-term list also picks from the other free agents, as
the page does.
    promised   value above replacement in the next two seasons, from what was known that day (trade_eval.Model on box scores
               up to it, plus earlier seasons)
    real       what he then gave: value above replacement x the share of games he played, 0 if he was gone. The season under
               way counts as far as it goes.

What it found (2026-12-29, dates in 2021-22 to 2024-25), value over the next two seasons:
    on a roster, 1 to 8 points of future value      promised 2.3, real 2.7: real / promised 1.18 [1.06, 1.30]
    free agents, 1 or more                          promised 1.0, real 1.3: 1.25 [0.73, 1.76]
So the values are fair on average. But among free agents a higher promise meant nothing: 1.1 for those promised 1 to 1.8 points,
1.4 for 1.8 to 3, 1.3 for more. On a roster it did: 1.4, 1.8, 2.4 and up. With the same promise of 1.8 or more, a free agent gave
1.4 and a rostered player 2.1. Hence dynasty.FREE_AGENT_CAP: 1.5, about the promise at which a rostered player gives 1.4.
The Breakouts tab's long-term list still picks well: 34% of the 53 players it would have shown were among the 156 best the
season after, against 12% of the other 691 free agents.

Weak spots: few free agents are promised much (79 rows, 41 players at 1.8 or more), and a player is there on several dates, so the
intervals resample players. The curves behind the values use earlier seasons only, so the first dates have the least to go on.
Read-only.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # run without pip install -e

import dynasty  # noqa: E402
import trade_eval as te  # noqa: E402
import trade_values as tv  # noqa: E402
from fbb import config  # noqa: E402

FIRST = 2022                                                   # the first season with box scores
DATES = ("11-29", "12-29", "01-29", "02-27")
MIN_MINUTES, RECENT = 14, 7                                    # a free agent somebody might pick up
BANDS = [0, 0.01, 1, 1.8, 3, 5, 8, 99]
SEED, BOOT = 20261229, 2000


def snapshots(seasons):
    """(season lines so far [season, day, PLAYER_ID, GP, MIN, LINE, last], rosters [season, day, nba_player_id]) on every date."""
    from fbb.db import read_sql
    days = [(s, f"{s if d < '07' else s - 1}-{d}") for s in seasons for d in DATES]
    cols = ", ".join(f'avg({c.lower()})::real AS "{c}"' for c in te.LINE)
    lines = read_sql(" UNION ALL ".join(
        f"""SELECT {s} AS season, '{d}' AS day, nba_player_id AS "PLAYER_ID", max(player_name) AS "PLAYER_NAME", count(*) AS "GP",
                   avg(minutes)::real AS "MIN", {cols}, max(game_date) AS last
            FROM core.player_games
            WHERE season = {s} AND season_type = 'Regular Season' AND minutes > 0 AND game_date < '{d}' GROUP BY 3""" for s, d in days))
    rosters = read_sql(" UNION ALL ".join(
        f"""SELECT {s} AS season, '{d}' AS day, x.nba_player_id
            FROM core.player_days p
            JOIN ref.espn_scoring_dates c ON c.season = p.season AND c.scoring_period = p.scoring_period
            JOIN ref.player_xwalk x ON x.espn_player_id = p.player_id
            WHERE p.season = {s} AND c.game_date = '{d}'""" for s, d in days))
    return lines, rosters


def real_value(ages, current):
    """{season: {nba id: value above replacement x share of games}}, and {season: ids of the POOL best (20+ games)}."""
    value, best = {}, {}
    for s, d in ages.groupby("season"):
        rows, p = te.zscore_season(d, 5 if s == current else 20, te.CATS)
        full = d.GP.max() if s == current else 82
        z9 = te.zrows(d, p, te.CATS)["z9"]
        value[s] = dict(zip(d.PLAYER_ID, np.maximum(z9 - p["repl9"], 0) * np.minimum(d.GP / full, 1)))
        best[s] = set(rows.nlargest(te.POOL, "z9").PLAYER_ID)
    return value, best


def promises(ages, lines, rosters, season, day):
    """One row per player on one date: what the model promised, now and later. regular: on a roster, or a free agent somebody
    might pick up today (MIN_MINUTES, RECENT)."""
    cur = lines[(lines.season == season) & (lines.day == day)]
    on = set(rosters[(rosters.season == season) & (rosters.day == day)].nba_player_id.astype(int))
    ago = (pd.Timestamp(day) - pd.to_datetime(cur["last"])).dt.days
    regular = on | set(cur[(cur.MIN >= MIN_MINUTES) & (ago <= RECENT)].PLAYER_ID.astype(int))
    everyone = on | set(cur.PLAYER_ID.astype(int))
    cur = cur.drop(columns=["season", "day", "last"]).astype({c: float for c in ["MIN"] + te.LINE})
    m = te.Model(te.merge_current_season(ages[ages.season <= season].copy(), cur, season), season, te.CATS)
    tv.fast_lines(m)
    out = []
    for pid in sorted(everyone):
        rows = [] if m.talent(pid)[0] is None else [r["VAR9"] for r in m.dynasty(pid, "", "")]
        out.append(dict(season=season, day=day, player=pid, rostered=pid in on, regular=pid in regular, five=sum(rows),
                        future=sum(rows[1:]), promised=sum(rows[1:3])))
    return pd.DataFrame(out)


def interval(q, num, den=None, boot=BOOT, seed=SEED):
    """num / den (default: the mean of num) with a 95% interval, resampling players."""
    g = q.assign(_n=q[num], _d=1.0 if den is None else q[den]).groupby("player")[["_n", "_d"]].sum().to_numpy(float)
    rng = np.random.default_rng(seed)
    x = [(lambda s: s[:, 0].sum() / s[:, 1].sum())(g[rng.integers(0, len(g), len(g))]) for _ in range(boot)]
    return g[:, 0].sum() / g[:, 1].sum(), *np.percentile(x, [2.5, 97.5])


def by_promise(t):
    """Promised and real value over the next two seasons, by future value, rostered players and free agents."""
    band = pd.cut(t.future, BANDS, right=False, labels=[f"{a:g} to {b:g}" for a, b in zip(BANDS, BANDS[1:])])
    g = t.assign(band=band).groupby(["rostered", "band"], observed=True)
    return g.agg(n=("player", "size"), players=("player", "nunique"), promised=("promised", "mean"), real=("real", "mean")).round(2)


def same_promise(t, low):
    """(free agents' real value, rostered players' real value with the same mix of promises), future value `low` and up."""
    f, r = t[~t.rostered & (t.future >= low)], t[t.rostered & (t.future >= low)]
    mix = (f.future // 0.5).value_counts(normalize=True)
    like = r.groupby(r.future // 0.5).real.mean().reindex(mix.index)
    return f.real.mean(), float((like * mix).sum() / mix[like.notna()].sum())


def stash_record(t, best, n=dynasty.STASHES):
    """How the Breakouts tab's long-term list would have done: share among the POOL best the season after, for the n free agents
    with the most 5-year value on each date (injured or not, as on the page) and for the other regular ones. Each player once a season."""
    f = t[~t.rostered].copy()
    f["listed"] = (f.groupby(["season", "day"]).five.rank(ascending=False, method="first") <= n) & (f.five > 0)
    f["listed"] = f.groupby(["season", "player"]).listed.transform("max")
    f = f[f.listed | f.regular].drop_duplicates(["season", "player"])
    f["good"] = [p in best.get(s + 1, set()) for p, s in zip(f.player, f.season)]
    return f.groupby("listed").good.agg(["size", "mean"])


def main():
    now = config.current_season()
    ages = pd.read_csv(te.AGES_CSV)
    ages["AGE"] = ages.AGE.round().astype(int)
    seasons = range(FIRST, now - 1)                            # two later seasons to look at, the second maybe under way
    lines, rosters = snapshots(seasons)
    value, best = real_value(ages, now)
    t = pd.concat([promises(ages, lines, rosters, s, d) for s, d in lines[["season", "day"]].drop_duplicates().itertuples(index=False)])
    t["real"] = [value[s + 1].get(p, 0.0) + value[s + 2].get(p, 0.0) for p, s in zip(t.player, t.season)]
    everyone, t = t, t[t.regular]
    print(f"{len(t)} rows on {len(t.groupby(['season', 'day']))} dates, seasons {seasons[0]}-{seasons[-1]}\n\n{by_promise(t).to_string()}\n")
    for label, q in (("rostered, 1 to 8 promised", t[t.rostered & t.future.between(1, 8)]), ("free agents, 1 or more", t[~t.rostered & (t.future >= 1)])):
        print("{:<28} real / promised {:.2f} [{:.2f}, {:.2f}]".format(label, *interval(q, "real", "promised")))
    for low in (1, dynasty.TRADE_PIECE):
        print("promised {} or more: a free agent gave {:.2f}, a rostered player with the same promise {:.2f}".format(low, *same_promise(t, low)))
    print(f"\nFree agents among the {te.POOL} best the season after, on the long-term list or not:\n{stash_record(everyone, best).round(3).to_string()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
