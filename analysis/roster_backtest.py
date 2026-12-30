"""Would following the Roster tab have won more categories? A replay of past seasons for analysis/roster_report.py.

    python analysis/roster_backtest.py --season 2025          # replay (about 5 min), save, print
    python analysis/roster_backtest.py --season 2026 --show   # print a saved replay again

One row = a team on the first day of a fantasy week (weeks 3 on, while 3 finished weeks remain ahead). Its roster is
frozen for those 3 weeks apart from the moves, which are all decided on day one and made one a day (the league's limit).

Known on the day: rosters and IR slots that day, box scores before it, the published schedule, and fbb-projection v3's
projections rebuilt from them (fbb.ml.backtest.asof_build). v3 was fit on 2022-2024, so 2025 and 2026 are out of its
sample. Free agents: on no roster that day and played in the last 7 days (there are no old injury tags). Franchise players
are never dropped and other drops pay for the future value they give up (dynasty.py, from season lines up to that day, at
that week's price), as on the page. Two differences: the page reads who is widely rostered today, the replay the season
before's final percentages; and the page moves a player who is out to an open IR slot, where the replay can only drop him.

Scored on what happened: each day the best legal lineup among the players who really played, the same rule with and
without the move, against the opponent's real starters' totals. gain = category wins per week with the move minus
without. So it grades the choice of player, not a manager's lineups.

Compared at the same moment, one move each: `report` (roster_report.plan), `proj` (lowest projected 9-cat value out,
highest free agent in), `last10` and `season` (the same on those averages), and holding (0 by definition).
`stream` rotates free agents through one spot from day one. `page` is the page's whole advice (roster_report.advise):
its swaps, then one spot to stream on the days after them. `blind` is the same advice without the price for later value
(franchise players are still kept), to show what that price costs now and what it saves: the last lines print what the
players swapped in and out gave the season after (dynasty_backtest.real_value).

Weak spots: a frozen roster is simpler than a real season; another manager might have taken the free agent, or he was on
waivers (old waiver states aren't stored). Two inputs are from the season's end: positions a player was eligible for, and
the dates postponed games were made up. Rows overlap in time, so intervals resample blocks of 3 consecutive weeks. SWAP_GAIN was set
on 2025 and checked on 2026. Results: roster_report's docstring.
Read-only; the replay is saved under data/ml/backtest (git-ignored).
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd

import dynasty
import roster_report as rr
import trade_eval as te
from dynasty_backtest import real_value
from fbb import config
from fbb.db import read_sql
from fbb.ml import backtest as B
from fbb.ml import features as F
from lineup import best_starters

VERSION = 3
AHEAD = 3                # matchups a decision looks ahead
FIRST_WEEK = 3           # no useful last-10 before that
RECENT = 7               # a free agent must have played in the last week
FLOOR = 10               # minutes per game before a last-10 / season average counts
LONG_TERM_FA = 60        # free agents given a long-term value, best projections first (for speed: the page's adds come from the best 25)
RULES = ("report", "proj", "last10", "season")
SEED = 20261223


def season_lines(pg, season, D, last=None):
    """Per-game lines this season before D in trade_eval's columns; last: each player's last n games only."""
    g = pg[(pg.season == season) & (pg.game_date < D) & (pg.minutes > 0)]
    if last:
        g = g.sort_values("game_date").groupby("nba_player_id").tail(last)
    a = g.groupby("nba_player_id")[["minutes"] + [B.COLS[c] for c in te.LINE]].mean()
    a.columns = ["MIN"] + te.LINE
    a["GP"] = g.groupby("nba_player_id").size()
    a["PLAYER_NAME"] = g.groupby("nba_player_id").player_name.last()
    return a.rename_axis("PLAYER_ID").reset_index()


def value_of(lines, params):
    """{nba id: 9-cat z} of lines with FLOOR+ minutes, on the season's scale."""
    x = lines[lines.MIN >= FLOOR]
    return dict(zip(x.PLAYER_ID.astype(int), te.zrows(x, params, te.CATS)["z9"]))


def replay(o, actual, ids, opp):
    """Real category wins per week. ids: players, or a function day -> players; opp: [weeks, LINE] real totals."""
    out = []
    for w, wk in enumerate(o.weeks):
        tot = np.zeros(len(te.LINE))
        for d in wk.days:
            on = [i for i in rr.at(ids, d) if (i, d) in actual]
            if on:
                k = best_starters([{"elig": o.elig.get(i, set())} for i in on],
                                  np.array([o.val.get(i, -9.0) for i in on]), np.ones(len(on), bool))
                tot += sum(actual[on[j], d] for j in k)
        r = te.compare(tot, opp[w])
        out.append(float((r > 0).sum() + 0.5 * (r == 0).sum()))
    return float(np.mean(out))


def run(season):
    t0 = time.time()
    L = B.load_league(season)
    pg = F.load_player_games(first=season - 1, last=season)
    ps, positions = F.load_player_seasons(), F.load_positions()
    sched = B.season_schedule(pg, season)
    pg = pg.assign(game_date=pd.to_datetime(pg.game_date), minutes=pd.to_numeric(pg.minutes, errors="coerce").fillna(0))
    model = B.load_model(VERSION)[0]
    ages = pd.read_csv(te.AGES_CSV)      # not te.load_player_seasons: it re-downloads and overwrites the file when
                                         # asked for seasons it lacks. This season's lines are replaced below
    espn = {n: e for e, n in L.nba_id.items()}
    cur = pg[(pg.season == season) & (pg.minutes > 0)]
    cur = cur.assign(espn=cur.nba_player_id.map(espn)).dropna(subset=["espn"])
    actual = {(int(i), int(d)): x for i, d, x in zip(cur.espn, L.sp(cur.game_date),
                                                     cur[[B.COLS[c] for c in te.LINE]].to_numpy(float))}
    # today's ownership isn't stored for past seasons, so the season before's final numbers mark the franchise players: known on the day
    known = {int(i): float(x) for i, x in read_sql("SELECT player_id, pct_owned FROM core.player_seasons "
             f"WHERE season = {int(season) - 1} AND pct_owned IS NOT NULL").itertuples(index=False)}
    ms = B.finished(L, L.matchups)
    per = L.days.groupby("matchup_period").scoring_period.agg(["min", "max"])
    done = sorted(set(ms.matchup_period))
    total = int(L.matchups.matchup_period.max())
    given = real_value(pd.read_csv(te.AGES_CSV), config.current_season())[0].get(season + 1, {})       # the season after
    later = lambda i: given.get(L.nba_id.get(i), 0.0)   # noqa: E731
    rows, players = [], []
    for mp in [p for p in done if p >= FIRST_WEEK and all(p + k in done for k in range(AHEAD))]:
        d0 = int(per.loc[mp, "min"])
        D = L.date(d0)
        today = L.days[L.days.scoring_period == d0]
        owned = set(today.player_id.astype(int))
        recent = set(cur[(cur.game_date < D) & (cur.game_date >= D - pd.Timedelta(days=RECENT))].espn.astype(int))
        free = sorted(recent - owned)
        who = B.teams_asof(pg, season, D, {L.nba_id[i] for i in owned | set(free) if i in L.nba_id})
        who["espn_player_id"] = who.nba_player_id.map(espn)
        _, anchors = B.asof_build(pg, ps, positions, season, D, who)
        weeks = [(p, int(per.loc[p, "min"]), int(per.loc[p, "max"])) for p in range(mp, mp + AHEAD)]
        g = B.game_rows(anchors, sched, D, min(L.date(weeks[-1][2]), D + pd.Timedelta(days=rr.MAX_DAYS)))
        real = anchors[anchors.nba_player_id > 0]
        ids = real.espn_player_id.astype(int).to_numpy()
        day = B.day_inputs(L, g, {"m": B.predict(model, real).set_axis(ids)}, {"m": B.predict(model, g)})
        games, val = {k: v["m"] for k, v in day.games.items()}, day.vals["m"]
        # long-term value and the simple rules' averages, from season lines up to D
        A = te.merge_current_season(ages[ages.season <= season], season_lines(pg, season, D), season)
        m = te.Model(A, season, te.CATS)
        m.line = fast(m)
        ranks, fut, young, _ = dynasty.long_term(m, [L.nba_id[i] for i in owned if i in L.nba_id] + [
            L.nba_id[i] for i in sorted((i for i in free if i in val), key=lambda i: -val[i])[:LONG_TERM_FA]])
        rank = {espn[n]: r for n, r in ranks.items()}
        franchise = {i for i in owned if dynasty.franchise(rank.get(i), known.get(i))}
        future = dynasty.future_values(owned, free, L.nba_id, fut, young)
        per_point = dynasty.rate(total - mp + 1)
        by = {"proj": val, **{k: {espn[n]: v for n, v in value_of(season_lines(pg, season, D, n10), m.PP[season]).items()
                                  if n in espn} for k, n10 in (("last10", 10), ("season", None))}}
        for team in sorted(today.team_id.unique()):
            mine = today[today.team_id == team]
            sch = ms[ms.matchup_period.between(mp, mp + AHEAD - 1) & ((ms.home_team_id == team) | (ms.away_team_id == team))]
            opp_of = {int(r.matchup_period): int(r.away_team_id if r.home_team_id == team else r.home_team_id)
                      for r in sch.itertuples()}
            wk = [rr.Week(p, list(range(lo, hi + 1)), today[(today.team_id == opp_of[p]) & (today.lineup_slot != "IR")]
                          .player_id.astype(int).tolist(), opp_of[p]) for p, lo, hi in weeks if p in opp_of]
            if not wk:
                continue
            o = rr.Outlook(games, val, L.elig, wk)
            opp = [B.actual_totals(L, w.opp_team, w.days[0], w.days[-1] + 1) for w in wk]
            roster = mine[mine.lineup_slot != "IR"].player_id.astype(int).tolist()
            drops = [i for i in roster if i not in franchise]
            fas = [i for i in free if i in val]
            adds = rr.candidates(o, fas)
            base = replay(o, actual, roster, opp)
            row = dict(season=season, week=mp, team=int(team), weeks=len(wk), hold=base, pred_hold=o.score(roster))
            if drops and adds:
                first = rr.swaps(o, roster, drops, adds, o.days[0])
                prev, mv = base, rr.plan(o, roster, drops, adds, o.days, min_gain=-9, first=first, future=future, per_point=per_point)
                for k, (dr, ad, gain, _) in enumerate(mv, 1):
                    got = replay(o, actual, rr.moved(roster, mv[:k]), opp)
                    row.update({f"report{k}_pred": gain, f"report{k}": got - prev, f"report{k}_drop": dr, f"report{k}_add": ad})
                    prev = got
                for rule, v in by.items():
                    dr, ad = min(drops, key=lambda i: v.get(i, -9)), max(fas, key=lambda i: v.get(i, -99))
                    alt = [i for i in roster if i != dr] + [ad]
                    row.update({f"{rule}1": replay(o, actual, alt, opp) - base, f"{rule}1_pred": o.score(alt) - o.score(roster)})
                st = rr.best_stream(o, roster, drops, fas, o.days)
                if st:
                    row.update(stream_adds=st["adds"], stream_pred=st["gain"],
                               stream=replay(o, actual, rr.streamed(roster, st["drop"], st["picks"]), opp) - base)
                for k, f in (("blind", None), ("", future)):          # the page's own advice last: its moves are used below
                    moves, st = rr.advise(o, roster, drops, fas, o.days, first=first, future=f, per_point=per_point)
                    after = rr.moved(roster, moves)
                    row.update({f"{k}moves": len(moves), f"{k}next_out": sum(later(x[0]) for x in moves), f"{k}next_in": sum(later(x[1]) for x in moves),
                                f"{k}pieces": sum(future.get(x[0], 0.0) >= dynasty.TRADE_PIECE for x in moves)})
                    if k:
                        end = rr.streamed(after, st["drop"], st["picks"]) if st else after
                        row.update(blind_pred=o.score(end) - o.score(roster), blind=replay(o, actual, end, opp) - base)
                row.update(swaps_pred=o.score(after) - o.score(roster), swaps=replay(o, actual, after, opp) - base,
                           streams=st is not None, stream_drop=st["drop"] if st else None, page_adds=len(moves) + (st["adds"] if st else 0))
                if st:
                    after = rr.streamed(after, st["drop"], st["picks"])
                row.update(page_pred=o.score(after) - o.score(roster), page=replay(o, actual, after, opp) - base)
            rows.append(row)
            # does a slump say anything the projection doesn't?
            for i in roster:
                fut = [actual[i, d] for w in wk for d in w.days if (i, d) in actual]
                if i in val and i in by["last10"] and i in by["season"] and len(fut) >= 3:
                    z = te.zrows(pd.Series(np.mean(fut, 0), index=te.LINE), m.PP[season], te.CATS)["z9"]
                    pr = [games[i, d][1] for w in wk for d in w.days if (i, d) in games]
                    zp = te.zrows(pd.Series(np.mean(pr, 0), index=te.LINE), m.PP[season], te.CATS)["z9"] if pr else np.nan
                    players.append(dict(week=mp, player=i, trend=by["last10"][i] - by["season"][i], season=by["season"][i],
                                        last10=by["last10"][i], proj=zp, future=z))
        print(f"  week {mp}: {len(rows)} team-weeks ({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(players)


def fast(m):
    rows = {(int(p), int(s)): i for i, (p, s) in reversed(list(enumerate(zip(m.A.PLAYER_ID, m.A.season))))}
    return lambda pid, s: m.A.iloc[rows[int(pid), int(s)]] if (int(pid), int(s)) in rows else None


def ci(x, week, boot=2000, block=3, seed=SEED):
    """Mean and 95% interval, resampling blocks of consecutive weeks (rows overlap for 3 weeks, teams share free agents)."""
    x, week = np.asarray(x, float), np.asarray(week)
    if not len(x):
        return np.nan, np.nan, np.nan
    ws = np.unique(week)
    s = {w: (x[week == w].sum(), (week == w).sum()) for w in ws}
    rng, out = np.random.default_rng(seed), []
    for _ in range(boot):
        st = rng.integers(0, len(ws), int(np.ceil(len(ws) / block)))
        pick = [ws[(a + k) % len(ws)] for a in st for k in range(block)][:len(ws)]
        out.append(sum(s[w][0] for w in pick) / max(sum(s[w][1] for w in pick), 1))
    return x.mean(), *np.percentile(out, [2.5, 97.5])


def summary(r, p):
    f = lambda x, w: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*ci(x, w))
    print(f"\n{len(r)} team-weeks, weeks {r.week.min()}-{r.week.max()}; holding wins {r.hold.mean():.2f} of 9 "
          f"(planned {r.pred_hold.mean():.2f})\nOne move for every team-week: category wins per week gained over holding")
    for k in RULES:
        x = r.dropna(subset=[f"{k}1"])
        print(f"  {k:<8}{f(x[f'{k}1'], x.week)}   helped {100 * (x[f'{k}1'] > 0).mean():.0f}% / hurt {100 * (x[f'{k}1'] < 0).mean():.0f}%"
              f"   planned {x[f'{k}1_pred'].mean():+.3f}")
    for k in RULES[1:]:
        x = r.dropna(subset=["report1", f"{k}1"])
        print(f"  report minus {k:<7}{f(x.report1 - x[f'{k}1'], x.week)}")
    x = r.dropna(subset=["stream"])
    print(f"  stream  {f(x.stream, x.week)}   planned {x.stream_pred.mean():+.3f}\n  stream minus report {f(x.stream - x.report1, x.week)}")
    for k, lab in (("swaps", "the page's swaps only"), ("page", "the page: swaps, then stream one spot"), ("blind", "the same, blind to later seasons")):
        print(f"  {lab}: {f(r[k].dropna(), r.week[r[k].notna()])}   planned {r[k + '_pred'].mean():+.3f}, {r['blindmoves' if k == 'blind' else 'moves'].mean():.1f} swaps"
              + (f", streams {100 * r.streams.mean():.0f}% of the time, {r.page_adds.mean():.0f} adds" if k == "page" else ""))
    print(f"  page minus stream alone {f((r.page - r.stream).dropna(), r.week[r.page.notna()])}   (stream alone: {r.stream_adds.mean():.0f} adds)")
    for k, lab in (("", "the page"), ("blind", "blind")):
        n = max(r[f"{k}moves"].sum(), 1)
        print(f"  the season after, value above replacement a swap, {lab}: {r[f'{k}next_out'].sum() / n:.2f} went out, {r[f'{k}next_in'].sum() / n:.2f} came in; "
              f"{100 * r[f'{k}pieces'].sum() / n:.0f}% of swaps gave up a trade piece")
    mv = pd.concat([r[["week", f"report{k}_pred", f"report{k}"]].set_axis(["week", "pred", "got"], axis=1).assign(move=k)
                    for k in range(1, rr.MAX_MOVES + 1) if f"report{k}" in r]).dropna()
    print("By move:"); [print(f"  move {k}: planned {g.pred.mean():+.3f}, got {f(g.got, g.week)}") for k, g in mv.groupby("move")]
    print("By planned gain (all moves):")
    for lo, hi in ((-9, .05), (.05, .1), (.1, .15), (.15, .2), (.2, .3), (.3, 9)):
        g = mv[(mv.pred >= lo) & (mv.pred < hi)]
        if len(g):
            print(f"  {lo:>5} to {hi:<4} n {len(g):<4} planned {g.pred.mean():+.3f}, got {f(g.got, g.week)}")
    p = p.dropna()
    print(f"Players ({len(p)}): future 9-cat z error (rmse) proj {np.sqrt(((p.future - p.proj) ** 2).mean()):.2f}, "
          f"season {np.sqrt(((p.future - p.season) ** 2).mean()):.2f}, last10 {np.sqrt(((p.future - p.last10) ** 2).mean()):.2f}")
    for lab, q in (("slump (<= -2)", p[p.trend <= -2]), ("steady", p[p.trend.abs() < 2]), ("hot (>= +2)", p[p.trend >= 2])):
        print(f"  {lab:<14} n {len(q):<5} season {q.season.mean():+.2f} last10 {q.last10.mean():+.2f} proj {q.proj.mean():+.2f} "
              f"-> really {q.future.mean():+.2f}; future minus proj {f(q.future - q.proj, q.week)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Replay the Roster tab's advice on a past season.")
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--show", action="store_true", help="print the saved replay instead of running it")
    a = ap.parse_args(argv)
    if a.season <= 2024:
        ap.error("the projection model was fit on 2022-2024: use 2025 or 2026")
    B.SAVE_DIR.mkdir(parents=True, exist_ok=True)
    paths = [B.SAVE_DIR / f"roster_{k}_{a.season}.csv" for k in ("moves", "players")]
    if not a.show:
        for df, path in zip(run(a.season), paths):
            df.to_csv(path, index=False)
    summary(*[pd.read_csv(p) for p in paths])
    return 0


if __name__ == "__main__":
    sys.exit(main())
