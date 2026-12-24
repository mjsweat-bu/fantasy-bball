"""Start/sit for one day of an H2H category matchup: which lineup gives the best chance to win the week.

    python analysis/lineup.py --team 4                      # next day you can still set (today until tip-off)
    python analysis/lineup.py --team 4 --date 2026-11-18
    python analysis/lineup.py --team 4 --week               # a lineup for every remaining day of the week
    python analysis/lineup.py --team 4 --avail "Jalen Duren=0.5" --sims 20000

Reads rosters, injury tags and the matchup score live from ESPN. Player lines come from the served
model projections (ml.player_projections, fbb.ml.score) by default; --proj blend uses ESPN's splits.

Method:
  1. Projection (--proj model, default): each player's line given he plays and his P(plays) for the
     target day's game (else his next one) from ml.player_projections, mapped to ESPN ids through
     ref.player_xwalk. When the table is missing or older than 36 hours, or a player has no rows,
     the blend is used (with a warning): this season (weight = games played), the last 15 days (half
     weight) and ESPN's preseason projection (worth 8 games). Shooting is projected as attempts and
     makes, so FG% and FT% come out of the simulated totals.
  2. Availability: with the model, each player has one chance of playing for a game today (the ET
     date the tool runs: ESPN's tag is today's) and one for any later game, from the model's P(plays)
     and the tag (fbb.ml.projections.combine_p_play): ACTIVE is calibrated on P and projected minutes
     and is higher today; OUT is 0 today and small later; DAY_TO_DAY and other tags take the smaller
     of the model's P and the tag's chance (fbb.league.PLAY_PROB). The target day uses its own value
     (a target day of tomorrow gets the later one, but OUT stays 0 on it: nobody is told to start an
     OUT player), and every other simulated day uses today's or the later one. Blend players use PLAY_PROB on every day (OUT and suspended don't play); IR-slot
     players never play. --avail "Name=p" sets the chance for every day.
  3. Simulation: each simulated game multiplies the player's line by one random factor, which
     stands in for minutes, foul trouble and blowouts. Counting stats are then Poisson draws, and
     makes are binomial draws from the simulated attempts.
  4. The other days: on every simulated day except the target day, both teams start their best
     legal lineup (PG SG SF PF C UT UT) from the players who actually play, ranked by 9-cat
     z-score. The same goes for the opponent on the target day: managers can react to news.
     Lineups lock per game (INDIVIDUAL_GAME), so today's games that haven't tipped off are still
     simulated; games already started count only through the live score, and the starters in them
     keep their slots (free_slots), for both teams. A bench player who fits none of the slots still
     open that day isn't part of the decision (no_slot).
  5. The decision: every legal set of your players who have a game on the target day is scored
     on the same random draws. Your choice is made before you know who sits, so a starter who
     sits scores 0. The lineup with the highest P(win week) is recommended (exact ties go to more
     expected category wins). The report also lists every lineup within 2 standard errors of it:
     players in all of those are locks, and the rest are toss-ups.
"""
import argparse, itertools, sys
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from fbb import config
from fbb.league import PLAY_PROB, SLOTS, play_prob
from fbb.ingest import client, matchup_period_for_day
from trade_eval import CATS, LINE, SIM_CATS, compare, zrows, zscore_season

ET = ZoneInfo('America/New_York')
SLOT_OF_ID = {0: 'PG', 1: 'SG', 2: 'SF', 3: 'PF', 4: 'C', 11: 'UT'}
IR_SLOT, BENCH_SLOT = 13, 12
STAT_ID = {'PTS': '0', 'REB': '6', 'AST': '3', 'STL': '2', 'BLK': '1', 'FG3M': '17', 'TOV': '11',
           'FGM': '13', 'FGA': '14', 'FTM': '15', 'FTA': '16'}
I = {c: i for i, c in enumerate(LINE)}
PRIOR_GAMES = 8          # ESPN's preseason projection counts as this many games
SHAPE = 8.0              # per-game gamma factor on the whole line: CV = 1/sqrt(8) ~ 0.35


# ---------------------------------------------------------------- ESPN data
def stat_entry(p, season, source, split):
    for s in p.get('stats', []):
        if s['seasonId'] == season and s['statSourceId'] == source and s['statSplitTypeId'] == split:
            return s
    return None


def per_game(s):
    avg = s.get('averageStats') or {}
    return np.array([float(avg.get(STAT_ID[c], 0.0)) for c in LINE])


def projection(p, season):
    """Blended per-game line and this season's games played, or (None, 0)."""
    cur, l15 = stat_entry(p, season, 0, 0), stat_entry(p, season, 0, 2)
    proj = stat_entry(p, season, 1, 0) or stat_entry(p, season - 1, 0, 0)    # no projection: last season
    gp = float((cur or {}).get('stats', {}).get('42', 0) or 0)
    gp15 = float((l15 or {}).get('stats', {}).get('42', 0) or 0)
    parts = []
    if gp: parts.append((gp, per_game(cur)))
    if gp15: parts.append((0.5 * gp15, per_game(l15)))
    if proj and proj.get('averageStats'): parts.append((PRIOR_GAMES, per_game(proj)))
    if not parts: return None, 0
    w = np.array([x[0] for x in parts])
    line = (w[:, None] * np.stack([x[1] for x in parts])).sum(0) / w.sum()
    line[I['FGM']] = min(line[I['FGM']], line[I['FGA']]); line[I['FTM']] = min(line[I['FTM']], line[I['FTA']])
    return np.clip(line, 0, None), gp


MODEL_COLS = {'PTS': 'pts', 'REB': 'reb', 'AST': 'ast', 'STL': 'stl', 'BLK': 'blk', 'FG3M': 'fg3m', 'TOV': 'tov',
              'FGM': 'fgm', 'FGA': 'fga', 'FTM': 'ftm', 'FTA': 'fta'}


def model_line(row):
    """A served projection row (fbb.ml.projections) as a LINE array, makes capped at attempts."""
    line = np.array([float(row[MODEL_COLS[c]]) for c in LINE])
    line[I['FGM']] = min(line[I['FGM']], line[I['FGA']]); line[I['FTM']] = min(line[I['FTM']], line[I['FTA']])
    return np.clip(line, 0, None)


def roster(team, season, overrides, proj=None, day=None, today=None):
    """Players with a line. proj (fbb.ml.projections.Projections) gives the line and P(plays) of his game on
    `day` (else his next); a player without rows gets the blend and source 'blend'. P(plays) of a game: 'p_today'
    on `today` (the ET date the tool runs, so the day of ESPN's injury tags; default now) and 'p_later' on any later
    day (fbb.ml.projections.p_play_days); 'p_play' is the one for `day`, except that OUT stays 0 there on any day: a
    lineup is set for it. IR slot 0 and --avail win on every day."""
    from fbb.ml.projections import p_play_days
    today = today or datetime.now(ET).date()
    rows = []
    for e in team['roster']['entries']:
        p = e['playerPoolEntry']['player']
        line, gp = projection(p, season)
        status = p.get('injuryStatus', 'ACTIVE')
        p_today = p_later = play_prob(status)
        source = 'blend'
        row = proj.get(p['id'], day) if proj is not None else None
        if row is not None:
            line, source = model_line(row), 'model'
            p_today, p_later = p_play_days(row['p_play'], status, PLAY_PROB, 1.0, minutes=row.get('minutes'))
        if e['lineupSlotId'] == IR_SLOT: p_today = p_later = 0.0
        if p['fullName'] in overrides: p_today = p_later = overrides[p['fullName']]
        rows.append({'name': p['fullName'], 'pro': p['proTeamId'], 'status': status, 'slot': e['lineupSlotId'],
                     'elig': {SLOT_OF_ID[s] for s in p['eligibleSlots'] if s in SLOT_OF_ID},
                     'p_play': p_today if day == today or status == 'OUT' else p_later,
                     'p_today': p_today, 'p_later': p_later,
                     'line': line, 'gp': gp, 'source': source})
    return [r for r in rows if r['line'] is not None]


def score_line(team_side):
    """Live matchup totals (games so far, including today's) in LINE order."""
    by = (team_side.get('cumulativeScoreLive') or team_side.get('cumulativeScore') or {}).get('scoreByStat') or {}
    return np.array([float((by.get(STAT_ID[c]) or {}).get('score') or 0) for c in LINE])


def period_days(req, target, mp, today, final):
    """Scoring periods of matchup period mp still to play (today onward), around the target day."""
    lo = target
    while lo - 1 >= today and matchup_period_for_day(req, lo - 1) == mp: lo -= 1
    hi = target
    while hi + 1 <= final and matchup_period_for_day(req, hi + 1) == mp: hi += 1
    return lo, hi


# ---------------------------------------------------------------- simulation
def draw(rng, means):
    """Integer stat lines for per-game means [..., LINE], one gamma factor per game."""
    g = rng.gamma(SHAPE, 1 / SHAPE, means.shape[:-1])[..., None]
    out = rng.poisson(means * g).astype(float)
    for m, a in (('FGM', 'FGA'), ('FTM', 'FTA')):
        pct = np.divide(means[..., I[m]], means[..., I[a]], out=np.zeros(means.shape[:-1]), where=means[..., I[a]] > 0)
        out[..., I[m]] = rng.binomial(out[..., I[a]].astype(int), np.clip(pct, 0, 1))
    out[..., I['FG3M']] = np.minimum(out[..., I['FG3M']], out[..., I['FGM']])
    return out


def legal(players, slots=SLOTS):
    """Slot for each player if they can all start together in `slots` (default: every lineup slot), else None."""
    if len(players) > len(slots): return None
    if not players: return []
    M = np.array([[0 if s in p['elig'] or s == 'UT' else 1 for s in slots] for p in players])
    r, c = linear_sum_assignment(M)
    if M[r, c].sum(): return None
    out = [None] * len(players)
    for ri, ci in zip(r, c): out[ri] = slots[ci]
    return out


def best_starters(players, val, avail, slots=SLOTS):
    """Indices of the highest-value legal lineup in `slots` among available players (most starters first)."""
    idx = np.flatnonzero(avail)
    if not len(idx) or not len(slots): return idx[:0]
    M = np.array([[-(val[i] + 100) if (s == 'UT' or s in players[i]['elig']) else 1e6 for s in slots] for i in idx])
    r, c = linear_sum_assignment(M)
    return idx[r[M[r, c] < 1e5]]


def p_on(p, sp, today):
    """P(plays) of a roster() player in a game on day sp: his p_today on `today` (the scoring period of the injury
    tags' day), his p_later on any other day; p_play when he has neither."""
    return p.get('p_today' if sp == today else 'p_later', p['p_play'])


def sim_team(rng, players, val, days, has_game, sims, free=None, today=None):
    """Totals [sims, LINE] over days, best lineup each day from who actually plays.
    has_game(pro team, day): a game that day that hasn't started yet. free(day): the slots still open
    that day (default: all; on a day in progress, starters whose game has tipped keep theirs).
    today: the scoring period of the injury tags' day; each player plays with p_on(p, day, today)."""
    tot = np.zeros((sims, len(LINE)))
    lines = np.stack([p['line'] for p in players])
    for d in days:
        plays = np.array([has_game(p['pro'], d) for p in players])
        if not plays.any(): continue
        slots = SLOTS if free is None else free(d)
        pp = np.array([p_on(p, d, today) for p in players])
        avail = (rng.random((sims, len(players))) < pp) & plays
        mask = np.zeros_like(avail); cache = {}
        for s in range(sims):
            key = avail[s].tobytes()
            if key not in cache: cache[key] = best_starters(players, val, avail[s], slots)
            mask[s, cache[key]] = True
        tot += (draw(rng, np.broadcast_to(lines, (sims,) + lines.shape)) * mask[..., None]).sum(1)
    return tot


def results(me, opp):
    """Category results [..., 9] (+1/0/-1 for me), P(win week) and expected categories won."""
    r = compare(me, opp)
    w, l = (r > 0).sum(-1), (r < 0).sum(-1)
    return r, (w > l) + 0.5 * (w == l), ((r > 0) + 0.5 * (r == 0)).sum(-1)


# ---------------------------------------------------------------- analysis
class LineupError(Exception):
    """No decision to make for that day (no games, day already past, nobody left to start)."""


def analyze(team, target_date=None, overrides=None, sims=10000, seed=7, proj=None, proj_note='blend (--proj blend)'):
    """Everything the report and the notebook need, as a dict.
    target_date None: today if any of your players' games are still to start, else the next such day.
    proj: served model projections (fbb.ml.projections.load()), or None for the blend."""
    if target_date is None:
        start = datetime.now(ET).date()
        for k in range(8):
            try: return analyze(team, start + timedelta(days=k), overrides, sims, seed, proj, proj_note)
            except LineupError: continue
        raise LineupError('no day in the next week where you have a player left to start')
    season = config.current_season()
    if isinstance(target_date, str): target_date = date.fromisoformat(target_date)
    overrides = overrides or {}
    req = client(season)
    now = datetime.now(ET)

    # NBA schedule: {pro team id: {scoring period: (start time ET, opponent abbrev, home?)}}
    pro = req.get(params={'view': 'proTeamSchedules_wl'})['settings']['proTeams']
    abbrev = {t['id']: t['abbrev'] for t in pro}
    games, official = {}, {}
    for t in pro:
        for sp, gs in t.get('proGamesByScoringPeriod', {}).items():
            g = gs[0]; home = g['homeProTeamId'] == t['id']
            games.setdefault(t['id'], {})[int(sp)] = (datetime.fromtimestamp(g['date'] / 1000, ET),
                                                      abbrev.get(g['awayProTeamId' if home else 'homeProTeamId'], '?'), home)
            official[g['id']] = (int(sp), g.get('statsOfficial', False), datetime.fromtimestamp(g['date'] / 1000, ET))
    # one scoring period per calendar day; fill in days with no NBA games (e.g. Thanksgiving)
    game_dates = {sp: v[0].date() for t in games.values() for sp, v in t.items()}
    sp0 = min(game_dates)
    sp_dates = {sp: game_dates[sp0] + timedelta(days=sp - sp0) for sp in range(1, max(game_dates) + 1)}
    target = next((sp for sp, d in sp_dates.items() if d == target_date), None)
    if target not in game_dates: raise LineupError(f'no NBA games on {target_date}')
    same_day = next((sp for sp, d in sp_dates.items() if d == now.date()), None)   # the injury tags' day (read now)

    lg = req.league_get(params={'view': ['mStatus', 'mSettings', 'mTeam']})
    today, final = lg['scoringPeriodId'], lg['status']['finalScoringPeriod']
    if target < today: raise LineupError(f'{target_date} is scoring period {target}; today is {today}: pick today or later')

    def has_game(pro_id, sp):
        """A game on day sp that hasn't tipped off (lineups lock per game)."""
        g = games.get(pro_id, {}).get(sp)
        return g is not None and (sp > today or g[0] > now)

    def free_slots(team_id, sp):
        """SLOTS minus those held on day sp by starters whose game has tipped: ESPN locks them where they are.
        From the raw roster, so a starter roster() leaves out (no stat line yet, e.g. a call-up) still counts."""
        out = list(SLOTS)
        for e in teams[team_id]['roster']['entries']:
            s, pro_id = SLOT_OF_ID.get(e.get('lineupSlotId')), e['playerPoolEntry']['player'].get('proTeamId')
            if s in out and sp in games.get(pro_id, {}) and not has_game(pro_id, sp):
                out.remove(s)
        return out
    names = {t['id']: t['name'].strip() for t in lg['teams']}

    d = req.league_get(params={'view': ['mMatchupScore', 'mScoreboard', 'mRoster'], 'scoringPeriodId': target})
    mp = matchup_period_for_day(req, target)
    if mp is None:
        raise LineupError(f"ESPN has no fantasy matchups for {target_date} (the next playoff round isn't set yet, or the season is over)")
    # playoff byes are schedule entries with no 'away' side
    m = next((x for x in d['schedule'] if x['matchupPeriodId'] == mp
              and team in (x['home']['teamId'], x.get('away', {}).get('teamId'))), None)
    if m is None or 'away' not in m:
        raise LineupError(f'team {team} has no opponent in week {mp} (a playoff bye, or out of the playoffs)')
    me_side, opp_side = (m['home'], m['away']) if m['home']['teamId'] == team else (m['away'], m['home'])
    opp_id = opp_side['teamId']
    lo, hi = period_days(req, target, mp, today, final)
    live = mp == lg['status']['currentMatchupPeriod']
    base_me = score_line(me_side) if live else np.zeros(len(LINE))
    base_opp = score_line(opp_side) if live else np.zeros(len(LINE))
    sim_days = list(range(lo, hi + 1))

    teams = {t['id']: t for t in d['teams']}
    mine = roster(teams[team], season, overrides, proj, target_date, now.date())
    theirs = roster(teams[opp_id], season, overrides, proj, target_date, now.date())
    unknown = [n for n in overrides if not any(p['name'] == n for p in mine + theirs)]

    # 9-cat value (z9 vs the top 156 rostered players) ranks players for the other days' lineups
    allp = [p for t in d['teams'] for p in roster(t, season, {}, proj, target_date, now.date())]
    pool = pd.DataFrame([dict(zip(LINE, p['line'])) | {'GP': max(p['gp'], 1)} for p in allp])
    _, params = zscore_season(pool, 0, CATS)
    zline = lambda p: zrows(pd.Series(dict(zip(LINE, p['line']))), params, CATS)
    for p in mine + theirs: p['z'] = zline(p)
    val_me, val_opp = np.array([p['z']['z9'] for p in mine]), np.array([p['z']['z9'] for p in theirs])

    rng = np.random.default_rng(seed); S = sims
    rest_me = sim_team(rng, mine, val_me, [x for x in sim_days if x != target], has_game, S,
                       lambda sp: free_slots(team, sp), same_day)
    tot_opp = base_opp + sim_team(rng, theirs, val_opp, sim_days, has_game, S, lambda sp: free_slots(opp_id, sp),
                                  same_day)

    # target day: my candidates' draws (p_play is the target day's P); availability is unknown when I set the lineup
    locked = [p for p in mine if target in games.get(p['pro'], {}) and not has_game(p['pro'], target)]
    free = free_slots(team, target)          # the target day's lineup fills only the slots locked starters don't hold
    left = [p for p in mine if has_game(p['pro'], target) and p['p_play'] > 0]
    if not left: raise LineupError(f'none of your players has a game left to start on {target_date}')
    C_, no_slot = [], []                     # no_slot: he could play, but the slots he fits are held by locked starters
    for p in left: (C_ if legal([p], free) else no_slot).append(p)
    if not C_:
        raise LineupError(f"your lineup for {target_date} is set: its players' games have started, and nobody left on "
                          f"your bench ({', '.join(p['name'] for p in no_slot)}) fits an open slot")
    plays = rng.random((S, len(C_))) < np.array([p['p_play'] for p in C_])
    tdraw = draw(rng, np.broadcast_to(np.stack([p['line'] for p in C_]), (S, len(C_), len(LINE)))) * plays[..., None]
    base = base_me + rest_me

    def sims_for(c):
        """Per-sim final totals and results for starting the candidate set c."""
        tot = base + tdraw[:, list(c)].sum(1) if len(c) else base
        r, win, cats = results(tot, tot_opp)
        return {'tot': tot, 'r': r, 'win': win, 'cats': cats}

    evals = []
    for k in range(min(len(C_), len(free)) + 1):
        for c in itertools.combinations(range(len(C_)), k):
            slots = legal([C_[j] for j in c], free)
            if slots is None: continue
            x = sims_for(c)
            evals.append({'set': c, 'slots': slots, 'p_win': x['win'].mean(), 'cats': x['cats'].mean(),
                          'per_cat': ((x['r'] > 0) + 0.5 * (x['r'] == 0)).mean(0), 'my_mean': x['tot'].mean(0)})
    best = max(evals, key=lambda e: (e['p_win'], e['cats']))
    find = lambda c: next(e for e in evals if set(e['set']) == set(c))
    current = [j for j, p in enumerate(C_) if p['slot'] not in (BENCH_SLOT, IR_SLOT)]
    greedy = best_starters(C_, np.array([p['z']['z9'] for p in C_]), np.ones(len(C_), bool), free)
    compared = {'RECOMMENDED': best, 'best 9-cat (z9) lineup': find(list(greedy))}
    if legal([C_[j] for j in current], free) is not None: compared['as currently set on ESPN'] = find(current)
    compared['start nobody'] = find([])

    # lineups statistically tied with the best (paired difference within 2 standard errors);
    # players in all of them are locks, the rest are toss-ups
    bw = sims_for(best['set'])['win']
    tied = []
    for e in sorted(evals, key=lambda e: -e['p_win'])[:30]:
        dd = sims_for(e['set'])['win'] - bw
        se = dd.std() / np.sqrt(S)
        if dd.mean() >= -2 * se - 1e-12: tied.append({**e, 'diff': dd.mean(), 'se': se})
    locks = set.intersection(*[set(e['set']) for e in tied])
    tossups = set.union(*[set(e['set']) for e in tied]) - locks

    # each player: best lineup with him vs without him (same random draws)
    marginal = []
    for j, p in enumerate(C_):
        w = max((e for e in evals if j in e['set']), key=lambda e: (e['p_win'], e['cats']))
        wo = max((e for e in evals if j not in e['set']), key=lambda e: (e['p_win'], e['cats']))
        marginal.append({'player': p['name'], 'start': j in best['set'], 'with': w, 'without': wo,
                         'if_out': [C_[k]['name'] for k in wo['set'] if k not in best['set']] if j in best['set'] else []})

    return dict(team=team, opp_id=opp_id, names=names, mp=mp, lo=lo, hi=hi, target=target, target_date=target_date,
                today=today, same_day=same_day, live=live, sp_dates=sp_dates, games=games, has_game=has_game,
                locked=locked, free=free, no_slot=no_slot,
                official=official, now=now, sim_days=sim_days,
                base_me=base_me, base_opp=base_opp, mine=mine, theirs=theirs, cands=C_, rest_me=rest_me,
                tot_opp=tot_opp, tdraw=tdraw, plays=plays, evals=evals, best=best, compared=compared,
                marginal=marginal, sims_for=sims_for, find=find, unknown=unknown, sims=S,
                proj_note=proj_note, blend_players=[p['name'] for p in mine + theirs if p['source'] == 'blend'] if proj else [],
                tied=tied, locks=locks, tossups=tossups)


def fmt9(v):
    """A LINE-ordered total as the 9 category values (FG% and FT% as ratios)."""
    return [v[I['PTS']], v[I['REB']], v[I['AST']], v[I['STL']], v[I['BLK']], v[I['FG3M']], v[I['TOV']],
            v[I['FGM']] / max(v[I['FGA']], 1e-9), v[I['FTM']] / max(v[I['FTA']], 1e-9)]


def player_table(R):
    """Target-day candidates: game, status, projected per-game line, z9, recommendation."""
    best, rows = R['best'], []
    for j, p in enumerate(R['cands']):
        t, opp, home = R['games'][p['pro']][R['target']]; l = p['line']
        rows.append({'player': p['name'], 'pos': '/'.join(s for s in SLOTS[:5] if s in p['elig']),
                     'game': f"{t:%H:%M} {'vs' if home else '@'} {opp}", 'status': p['status'], 'p_play': p['p_play'],
                     'now': SLOT_OF_ID.get(p['slot'], 'BE'),
                     **dict(zip(['PTS', 'REB', 'AST', 'STL', 'BLK', '3PM', 'TO'], l[[I[c] for c in LINE[:7]]])),
                     'FG%': l[I['FGM']] / max(l[I['FGA']], 1e-9), 'FGA': l[I['FGA']],
                     'FT%': l[I['FTM']] / max(l[I['FTA']], 1e-9), 'FTA': l[I['FTA']], 'z9': p['z']['z9'],
                     'START': best['slots'][best['set'].index(j)] if j in best['set'] else '-'})
    return pd.DataFrame(rows)


def report(R):
    pct = lambda x: f'{100 * x:.1f}%'
    names, S, best = R['names'], R['sims'], R['best']
    for n in R['unknown']: print(f'warning: --avail name not on either roster: {n}')
    print(f"projections: {R['proj_note']}")
    if R['blend_players']: print(f"warning: no model projection, blend used for: {', '.join(R['blend_players'])}")
    print(f"{names[R['team']]} vs {names[R['opp_id']]}: matchup period {R['mp']}, days {R['lo']}-{R['hi']} "
          f"({R['sp_dates'][R['lo']]:%a %b %d} - {R['sp_dates'][R['hi']]:%a %b %d})")
    if R['live']:
        r0 = compare(R['base_me'], R['base_opp'])
        print(f'score so far (live, through today): {(r0 > 0).sum()}-{(r0 < 0).sum()}-{(r0 == 0).sum()}')
        live_games = [g for g, (sp, ok, t) in R['official'].items() if sp == R['today'] and not ok and t <= R['now']]
        if live_games:
            print(f"  note: {len(live_games)} of today's NBA games are in progress; their remaining minutes are not simulated")
    left = lambda ps: sum(p_on(p, x, R.get('same_day')) for p in ps for x in R['sim_days'] if R['has_game'](p['pro'], x))
    print(f"expected player-games left: you {left(R['mine']):.1f}, opponent {left(R['theirs']):.1f}; {S} sims\n")

    print(f"=== {R['target_date']:%a %b %d} (scoring period {R['target']}): your players with a game")
    print(player_table(R).round(2).to_string(index=False))
    out_ = [p['name'] for p in R['mine'] if R['has_game'](p['pro'], R['target']) and p['p_play'] == 0]
    if out_: print('not counted for this day (OUT / IR / suspended):', ', '.join(out_))
    if R['locked']: print('locked (game already started):', ', '.join(p['name'] for p in R['locked']))
    if R['no_slot']: print('has a game, but fits no open slot:', ', '.join(p['name'] for p in R['no_slot']))
    print('no game:', ', '.join(p['name'] for p in R['mine'] if R['target'] not in R['games'].get(p['pro'], {})) or '-')

    print('\n=== Lineups compared (difference vs recommended: paired over the same sims, ± 1 standard error)')
    bw = R['sims_for'](best['set'])['win']
    rows = {}
    for k, e in R['compared'].items():
        diff = R['sims_for'](e['set'])['win'] - bw
        rows[k] = {'starters': len(e['set']), 'P(win week)': pct(e['p_win']),
                   'vs rec.': '' if e is best else f"{100 * diff.mean():+.1f} ± {100 * diff.std() / np.sqrt(S):.1f}",
                   'exp cats won': round(e['cats'], 2), **{c: pct(v) for c, v in zip(SIM_CATS, e['per_cat'])}}
    print(pd.DataFrame(rows).T.to_string())

    print('\n=== Projected final totals (mean), recommended lineup')
    print(pd.DataFrame({'you': fmt9(best['my_mean']), 'opponent': fmt9(R['tot_opp'].mean(0)),
                        'P(you win cat)': best['per_cat']}, index=SIM_CATS).round(3).T.to_string())

    print('\n=== Each player: best lineup with him starting vs without him')
    for m in R['marginal']:
        note = f"   if he sits/is ruled out: start {', '.join(m['if_out'])}" if m['if_out'] else ''
        print(f"  {m['player']:<24} with {pct(m['with']['p_win']):>6} / {m['with']['cats']:.2f} cats   without "
              f"{pct(m['without']['p_win']):>6} / {m['without']['cats']:.2f} cats{note}")

    C_ = R['cands']
    starts = sorted(zip(best['slots'], [C_[j]['name'] for j in best['set']]), key=lambda x: SLOTS.index(x[0]))
    print(f"\nSTART ({len(starts)}): " + ', '.join(f'{s} {n}' for s, n in starts))
    print('BENCH (has a game): ' + (', '.join(p['name'] for j, p in enumerate(C_) if j not in best['set']) or '-'))
    print(f"\n{len(R['tied'])} lineup(s) are within 2 standard errors of this one (see notebooks/lineup.ipynb).")
    print('  locks (in every one): ' + (', '.join(C_[j]['name'] for j in sorted(R['locks'])) or '-'))
    print('  toss-ups for the remaining spots: ' + (', '.join(C_[j]['name'] for j in sorted(R['tossups'])) or '-'))


def plan_week(team, overrides=None, sims=10000, seed=7, proj=None, proj_note='blend (--proj blend)'):
    """analyze() for the next day you can set and every later day of the same matchup week.
    Each day is optimized with the other days played by the best 9-cat lineup, from today's
    injury tags, so the later days are a plan: rerun each morning."""
    first = analyze(team, None, overrides, sims, seed, proj, proj_note)
    days = [first]
    for sp in range(first['target'] + 1, first['hi'] + 1):
        try: days.append(analyze(team, first['sp_dates'][sp], overrides, sims, seed, proj, proj_note))
        except LineupError: continue
    return days


def week_table(days):
    """One row per day: recommended starters by slot, bench, P(win week)."""
    rows = []
    for R in days:
        C_, best = R['cands'], R['best']
        cols = ['PG', 'SG', 'SF', 'PF', 'C', 'UT', 'UT2']
        slot_of = {}
        for s, j in zip(best['slots'], best['set']):
            slot_of['UT2' if s == 'UT' and 'UT' in slot_of else s] = C_[j]['name']
        rows.append({'day': f"{R['target_date']:%a %b %d}", 'P(win week)': f"{100 * best['p_win']:.1f}%",
                     'exp cats': round(best['cats'], 2), 'start': len(best['set']),
                     **{c: slot_of.get(c, '-') for c in cols},
                     'bench (has a game)': ', '.join(p['name'] for j, p in enumerate(C_) if j not in best['set']) or '-',
                     'toss-ups': ', '.join(C_[j]['name'] for j in sorted(R['tossups'])) or '-'})
    return pd.DataFrame(rows)


def load_projections(kind, load=None):
    """(Projections or None, note) for --proj; 'model' falls back to the blend with a warning on stderr."""
    if kind == 'blend': return None, 'blend (--proj blend)'
    if load is None:
        from fbb.ml.projections import load
    proj, note = load()
    if proj is None:
        print(f'warning: model projections not used ({note}); falling back to the blend', file=sys.stderr)
        return None, f'blend (fallback: {note})'
    return proj, f'model {note}'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--team', type=int, required=True, help='your ESPN team_id')
    ap.add_argument('--date', help='YYYY-MM-DD (US Eastern); default: today until your last tip-off, then tomorrow')
    ap.add_argument('--week', action='store_true', help='also plan every later day of the matchup week')
    ap.add_argument('--avail', action='append', default=[], help='"Name=0.5": chance a player plays each game')
    ap.add_argument('--sims', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--proj', choices=['model', 'blend'], default='model',
                    help='player lines: served model projections (default; falls back to the blend) or the ESPN blend')
    a = ap.parse_args(argv)
    overrides = {k.strip(): float(v) for k, v in (s.rsplit('=', 1) for s in a.avail)}
    proj, note = load_projections(a.proj)
    try:
        if not a.week: return report(analyze(a.team, a.date, overrides, a.sims, a.seed, proj, note))
        days = plan_week(a.team, overrides, a.sims, a.seed, proj, note)
    except LineupError as e:
        sys.exit(str(e))
    report(days[0])
    print('\n=== Plan for the rest of the week (each day optimized with the others at the best 9-cat lineup;'
          ' later days use today\'s injury tags, so rerun each morning)')
    print(week_table(days).to_string(index=False))


if __name__ == '__main__':
    main()
