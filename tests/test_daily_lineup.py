"""analysis/daily_lineup.py: projections, lineups, odds and the full report on a
small made-up league. No network: a fake stands in for fbb.espn_live.LiveLeague."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import daily_lineup as dl  # noqa: E402
from fbb import league  # noqa: E402

SEASON = 2027
CATS = [dl.PTS, dl.REB, dl.AST, dl.TPM, dl.STL, dl.BLK, dl.FGP, dl.FTP, dl.TO]


def avg(pts=10, reb=4, ast=3, tpm=1, stl=1, blk=0.5, to=1.5, fgm=4, fga=9, ftm=2, fta=2.5, gp=10):
    s = {"0": pts, "6": reb, "3": ast, "17": tpm, "18": tpm * 2.8, "2": stl, "1": blk, "11": to,
         "13": fgm, "14": fga, "15": ftm, "16": fta, "42": gp}
    return s


def split(prefix, season=SEASON, gp=10, **kw):
    return {"id": f"{prefix}{season}", "averageStats": avg(gp=gp, **kw), "stats": {"42": gp}}


def pool_entry(pid, name, team, slots, status="ONTEAM", injury="ACTIVE", **line):
    stats = [split("00", **line), split("02", gp=5, **line), split("10", **line)]
    return {"id": pid, "status": status, "onTeamId": 0, "player": {
        "id": pid, "fullName": name, "proTeamId": team, "eligibleSlots": slots + [11, 12, 13],
        "injuryStatus": injury, "droppable": True, "stats": stats, "ownership": {"percentOwned": 10}}}


def player(pid, slots, **line):
    return dl.make_player(pool_entry(pid, f"P{pid}", 1, slots, **line), SEASON)


# --- unit pieces -------------------------------------------------------------------

def test_per_game_line_blends_splits_and_needs_some_stats():
    stats = [split("00", pts=20, gp=15), split("02", pts=30, gp=6), split("10", pts=10)]
    line = dl.per_game_line(stats, SEASON)
    assert line[dl.PTS] == pytest.approx((0.45 * 20 + 0.25 * 30 + 0.30 * 10) / 1.0)
    assert dl.per_game_line([], SEASON) is None
    # thin current season: last season's average joins the blend
    thin = [split("00", pts=20, gp=1), split("00", season=SEASON - 1, pts=10, gp=70)]
    assert 10 < dl.per_game_line(thin, SEASON)[dl.PTS] < 20


def test_best_lineup_respects_positions_and_benches_negative_value():
    slots = [0, 1, 4, 11]               # PG SG C UT
    pg, sg, c, wing, bad = (player(1, [0]), player(2, [1]), player(3, [4]), player(4, [2]),
                            player(5, [0]))
    lineup = dl.best_lineup([(pg, 5), (sg, 4), (c, 3), (wing, 2), (bad, -1)], slots)
    assert lineup == {1: 0, 2: 1, 3: 4, 4: 11}
    # a negative-value player stays out even with an open slot...
    assert 5 not in dl.best_lineup([(pg, 5), (bad, -1)], slots)
    # ...unless slots must be filled (projecting a team that starts everyone)
    assert 5 in dl.best_lineup([(pg, 5), (bad, -1)], slots, allow_empty=False)
    # a center can't play PG
    assert dl.best_lineup([(c, 3)], [0]) == {}


def test_week_odds_and_leverage():
    win, tie, exp = dl.week_odds([0.5] * 9)
    assert win == pytest.approx(0.5) and tie == 0 and exp == pytest.approx(4.5)
    assert dl.week_odds([1.0] * 5 + [0.0] * 4)[0] == pytest.approx(1.0)
    # 8 categories: a 4-4 split is a tie
    assert dl.week_odds([1.0] * 4 + [0.0] * 4)[1] == pytest.approx(1.0)

    week = dl.Week(season=SEASON, today=1, days=[1], cats=[dl.PTS, dl.REB, dl.TO], reverse={dl.TO},
                   slots=[11], me={}, opp={}, my_team={}, opp_team={}, matchup_period=1)
    odds = {dl.PTS: dict(p=0.999, density=0.0001, sd=10),     # decided
            dl.REB: dict(p=0.5, density=0.1, sd=4),           # coin flip
            dl.TO: dict(p=0.5, density=0.1, sd=3)}
    lev = dl.leverage(week, odds)
    assert abs(lev[dl.PTS]) < 1e-3
    assert lev[dl.REB] > 0 and lev[dl.TO] < 0                 # more turnovers hurt


# --- full report on a fake league -------------------------------------------------

TODAY, LAST = 10, 12
TIP = (1795055400000 + TODAY * 86400000) / 1000     # today's fake tip-off (NBA team 1), in seconds
# the fake games are in November 2026: builds that plan today's games pass this, not the real clock
BEFORE_TIP = dl.datetime.fromtimestamp(TIP - 3600, tz=dl.timezone.utc)
SLOT_COUNTS = {"0": 1, "1": 1, "2": 1, "3": 1, "4": 1, "11": 2, "12": 9, "13": 2}


def roster_entry(pool, slot):
    return {"lineupSlotId": slot, "playerPoolEntry": pool, "injuryStatus": "NORMAL"}


class FakeLive:
    """Two teams of eight, NBA teams 1-4. Team 1 plays every day, team 2 never."""
    season = SEASON

    def __init__(self, games_today=True):
        self.games_today = games_today
        mine = [pool_entry(100 + i, f"Mine {i}", 1 + i % 3, [i % 5]) for i in range(8)]
        mine[7] = pool_entry(107, "Mine Hurt", 1, [0], injury="OUT", pts=30)
        theirs = [pool_entry(200 + i, f"Theirs {i}", 1 + i % 3, [i % 5], pts=12) for i in range(8)]
        self.fas = [pool_entry(300, "Big Man", 1, [4], status="FREEAGENT", reb=14, blk=3, pts=14),
                    pool_entry(301, "Waiver Guy", 1, [4], status="WAIVERS", reb=15, blk=3),
                    pool_entry(302, "No Games", 2, [0], status="FREEAGENT", pts=40)]

        def team(tid, name, pools, slots):
            return {"id": tid, "name": name, "roster": {"entries": [roster_entry(p, s) for p, s in zip(pools, slots)]},
                    "transactionCounter": {"matchupAcquisitionTotals": {}}}
        self._league = {
            "scoringPeriodId": TODAY,
            "status": {"isActive": True, "finalScoringPeriod": 100, "currentMatchupPeriod": 2},
            "settings": {
                "rosterSettings": {"lineupSlotCounts": SLOT_COUNTS},
                "scoringSettings": {"scoringItems": [{"statId": c, "isReverseItem": c == dl.TO} for c in CATS]},
                "acquisitionSettings": {"matchupAcquisitionLimit": 1, "matchupLimitPerScoringPeriod": True},
            },
            "teams": [team(4, "Me", mine, [0, 1, 2, 3, 4, 11, 11, 13]),
                      team(6, "Them", theirs, [0, 1, 2, 3, 4, 11, 11, 12])],
        }

    def league(self):
        return self._league

    def today(self):
        return TODAY

    def pro_schedule(self):
        def games(team, every):
            if not self.games_today and every:
                return {}
            return {str(sp): [{"homeProTeamId": team, "awayProTeamId": 4, "date": 1795055400000 + sp * 86400000}]
                    for sp in range(TODAY, LAST + 1) if every or sp == TODAY + 1}
        return [{"id": 1, "abbrev": "AAA", "proGamesByScoringPeriod": games(1, True)},
                {"id": 2, "abbrev": "BBB", "proGamesByScoringPeriod": {}},
                {"id": 3, "abbrev": "CCC", "proGamesByScoringPeriod": games(3, False)},
                {"id": 4, "abbrev": "DDD", "proGamesByScoringPeriod": {}}]

    def matchup_period_of(self, sp):
        return 2 if sp <= LAST else 3

    def day(self, sp):
        score = lambda pts: {"cumulativeScore": {"scoreByStat": {"0": {"score": pts}, "6": {"score": 20}}}}  # noqa: E731
        return [{"matchupPeriodId": self.matchup_period_of(sp),
                 "home": {"teamId": 4, **score(100)}, "away": {"teamId": 6, **score(90)}}]

    def free_agents(self, sp):
        return self.fas


def test_report_end_to_end():
    md, summary = dl.build(FakeLive(), team_id=4, now=BEFORE_TIP)
    assert md is not None, summary
    assert "week 2, Me vs Them" in md
    assert "## Start today" in md and "## Waiver wire" in md
    start = md.split("## Start today")[1].split("##")[0]
    assert "Mine 0" in start                       # plays today (NBA team 1)
    assert "started" not in next(ln for ln in start.splitlines() if "| Mine 0 |" in ln)   # planned, not locked
    assert "locked in on ESPN" not in start and "under way" not in start
    assert "Mine 1" not in start.split("**")[0]     # team 2 never plays
    assert "Mine Hurt" not in start                  # OUT and on IR
    waiver = md.split("## Waiver wire")[1]
    assert "Big Man" in waiver                       # free agent with games and boards
    assert "Waiver Guy" not in waiver                # on waivers: can't play today
    assert "No Games" not in waiver
    assert "1 add per day" in waiver
    assert 0 <= summary["win"] <= 1
    # the same waiver table as data (dashboard/api)
    adds = [p["add"] for p in summary["pickups"]]
    assert "Big Man" in adds and "Waiver Guy" not in adds
    top = summary["pickups"][0]
    assert top["d_win"] > 0 and abs(top["win"] - summary["roster_win"] - top["d_win"]) < 1e-9
    assert top["when"] and isinstance(top["helps"], list)


def test_no_games_today_is_quiet():
    md, reason = dl.build(FakeLive(games_today=False), team_id=4)
    assert md is None and "no NBA games" in reason


def test_after_first_tip_adds_count_from_tomorrow():
    late = dl.datetime(2030, 1, 1, tzinfo=dl.timezone.utc)          # long after every fake tip-off
    md, _ = dl.build(FakeLive(), team_id=4, now=late)
    waiver = md.split("## Waiver wire")[1]
    assert "adds count from tomorrow" in waiver
    assert "| today" not in waiver


def test_rest_of_week_and_avail_override():
    md, _ = dl.build(FakeLive(), team_id=4, avail={"Mine 0": 0.0}, now=BEFORE_TIP)
    rest = md.split("## Rest of the week")[1].split("## Categories")[0]
    assert rest.count("\n| ") >= 3                                 # header row + one row per later day
    start = md.split("## Start today")[1].split("##")[0]
    assert not [ln for ln in start.splitlines() if ln.startswith("| ") and "Mine 0" in ln]   # ruled out
    assert "Mine 0 (--avail)" in start


def test_preview_of_a_later_week():
    md, summary = dl.build(FakeLive(), team_id=4, week_no=3)
    assert md is not None, summary
    assert md.startswith("# Preview: week 3, Me vs Them")
    cats = md.split("## Categories")[1].split("Swing ●")[0]
    assert "| — | — |" in cats                                      # nothing played yet


# --- add-day timing ------------------------------------------------------------------

def timing_case(fa_days):
    """One UT slot. My weak player plays days 1-2; the free agent plays fa_days."""
    def p(pid, name, days, pts, status=""):
        x = player(pid, [0], pts=pts, reb=pts / 3)
        x.name, x.games, x.fa_status = name, {sp: {} for sp in days}, status
        return x
    star = p(1, "Star", [], 30)                  # rostered, never plays this week
    weak = p(2, "Weak", [1, 2], 4)
    fa = p(3, "Streamer", fa_days, 20, "FREEAGENT")
    opp = [p(9, "Opp", [1, 2, 3], 12)]
    week = dl.Week(season=SEASON, today=1, days=[1, 2, 3], cats=CATS, reverse={dl.TO}, slots=[11],
                   me={}, opp={}, my_team={}, opp_team={}, matchup_period=2)
    scale = dl.generic_scaler([star, weak, fa] + opp, CATS, {dl.TO})
    for x in (star, weak, fa):
        x.season_value = dl.generic_value(x, CATS, {dl.TO}, scale)
    gen = lambda x: dl.generic_value(x, CATS, {dl.TO}, scale) + 10.0   # noqa: E731
    opp_lineups, _ = dl.plan(opp, week.days, week.slots, gen, allow_empty=False)
    base = dl.solve(week, [star, weak], opp_lineups, scale)
    return week, [star, weak], [fa], opp_lineups, base, scale


def test_add_day_waits_for_the_dropped_players_last_game():
    week, mine, fas, opp_lineups, base, scale = timing_case(fa_days=[3])
    _, picks = dl.waiver_moves(week, mine, fas, opp_lineups, base, scale)
    assert picks and picks[0].drop.name == "Weak"
    assert picks[0].add_day == 3 and picks[0].drop_games_lost == 0   # Weak plays days 1-2 first


def test_add_day_is_today_when_the_free_agent_plays_now():
    week, mine, fas, opp_lineups, base, scale = timing_case(fa_days=[1, 2, 3])
    _, picks = dl.waiver_moves(week, mine, fas, opp_lineups, base, scale)
    assert picks and picks[0].add_day == 1 and picks[0].games_left == 3
    _, kept = dl.waiver_moves(week, mine, fas, opp_lineups, base, scale, keep={"Weak"})
    assert all(x.drop.name != "Weak" for x in kept)


def test_franchise_players_and_future_value_are_not_dropped_for_one_week(monkeypatch):
    import dynasty
    week, mine, fas, opp_lineups, base, scale = timing_case(fa_days=[1, 2, 3])
    moves = lambda **k: dl.waiver_moves(week, mine, fas, opp_lineups, base, scale, keep={"Star"}, **k)[1]   # noqa: E731
    weak, fa = mine[1], fas[0]
    pick = next(x for x in moves() if x.drop is weak)
    assert pick.future == 0
    # a franchise player by long-term value, or on a roster in nearly every ESPN league (live, so it works without the database)
    assert all(x.drop is not weak for x in moves(dynasty=dl.Values(rank={weak.id: 1})))
    weak.owned = 99.0
    assert all(x.drop is not weak for x in moves())
    weak.owned = 5.0
    # a little later value can go if the week is worth it, more than that can't
    kept = next(x for x in moves(dynasty=dl.Values(future={weak.id: 1.0})) if x.drop is weak)
    assert kept.future == -1.0 and kept.d_cats == pytest.approx(pick.d_cats) and pick.d_cats > dl.price({weak.id: 1.0}, weak.id)
    monkeypatch.setattr(dynasty, "DYNASTY_COST", 2 * dynasty.HORIZON * pick.d_cats)
    assert all(x.drop is not weak for x in moves(dynasty=dl.Values(future={weak.id: 1.0})))
    monkeypatch.undo()
    # a trade piece doesn't go for one week, whoever is out there
    assert all(x.drop is not weak for x in moves(dynasty=dl.Values(future={weak.id: dynasty.TRADE_PIECE, fa.id: 9.0})))
    # of two drops that help about as much this week, the one worth nothing later goes
    twin = dl.Player(**{**vars(weak), "id": 77, "name": "Twin", "season_value": weak.season_value + 0.1})
    mine.append(twin)
    assert moves()[0].drop is weak and moves(dynasty=dl.Values(future={weak.id: 0.05}))[0].drop is twin


def test_nobody_is_dropped_when_there_is_room():
    week, mine, fas, opp_lineups, base, scale = timing_case(fa_days=[1, 2, 3])
    moves = lambda room, **k: dl.waiver_moves(week, mine, fas, opp_lineups, base, scale, room=room, **k)[1]   # noqa: E731
    pick = moves((1, 0))[0]                                 # an open spot
    assert pick.drop is None and not pick.to_ir and pick.drop_games_lost == 0 and pick.instead_of == "nobody (open spot)"
    assert all(x.drop is None for x in moves((1, 1)))
    assert moves((0, 1))[0].drop is not None                # an open IR slot, but nobody is out
    star = mine[0]
    star.status = "OUT"                                     # a franchise player can wait on IR
    pick = moves((0, 1), dynasty=dl.Values(rank={star.id: 1}, future={star.id: 30.0}), keep={"Star", "Weak"})[0]
    assert pick.drop is star and pick.to_ir and pick.future == 0 and pick.instead_of == "nobody (Star to IR)"
    assert all(x.to_ir for x in moves((0, 1)))              # and Weak isn't dropped either
    assert moves((0, 0), keep={"Star", "Weak"}) == []       # no room, nobody to drop


def test_team_room_counts_every_entry():
    settings = {"rosterSettings": {"lineupSlotCounts": {"0": 1, "11": 2, "12": 3, "13": 2, "5": 0}}}         # 6 spots and 2 IR slots
    entry = lambda slot, tag: {"lineupSlotId": slot, "playerPoolEntry": {"player": {"injuryStatus": tag}}}   # noqa: E731
    room = lambda active, out, healthy=0: dl.team_room(   # noqa: E731
        [entry(dl.BENCH, "OUT")] * active + [entry(dl.IR, "OUT")] * out + [entry(dl.IR, None)] * healthy, settings)
    assert room(6, 2) == (0, 0) and room(5, 1) == (1, 1)
    assert room(5, 1, healthy=1) == (0, 1)                  # a healthy player on IR takes the open spot


def test_pickups_as_data_when_somebody_can_go_to_ir_and_when_adds_are_blocked():
    live = FakeLive()
    live._league["settings"]["rosterSettings"] = {"lineupSlotCounts": {**SLOT_COUNTS, "12": 1}}             # 8 spots, 2 IR slots
    entries = live._league["teams"][0]["roster"]["entries"]
    entries[-1]["lineupSlotId"] = dl.BENCH                  # Mine Hurt is out, on the bench, and the roster is full
    md, summary = dl.build(live, team_id=4, now=BEFORE_TIP)
    pick = summary["pickups"][0]
    assert (pick["drop"], pick["to_ir"], pick["drop_games_lost"]) == (None, "Mine Hurt", 0)
    assert "nobody (Mine Hurt to IR)" in md and summary["pickup"].endswith("drop nobody (Mine Hurt to IR)")
    # healthy again and still on IR: adds are blocked, and the eighth spot is his
    entries[-1]["lineupSlotId"] = dl.IR
    entries[-1]["playerPoolEntry"]["player"]["injuryStatus"] = "ACTIVE"
    md, summary = dl.build(live, team_id=4, now=BEFORE_TIP)
    assert "ESPN blocks every add until you move Mine Hurt" in summary["acq_note"] and "**Healthy on IR:** Mine Hurt" in md
    assert all(p["drop"] and not p["to_ir"] for p in summary["pickups"])


def test_week_flag_plans_even_without_games_today():
    md, reason = dl.build(FakeLive(games_today=False), team_id=4, week_no=2)
    assert md is not None, reason
    assert "## Rest of the week" in md


# --- served model projections --------------------------------------------------------

def fake_proj(ids, pts=25.0, p_play=0.7):
    import datetime as dt

    import pandas as pd

    from fbb.ml.projections import Projections
    line = {"pts": pts, "reb": 5.0, "ast": 4.0, "stl": 1.0, "blk": 1.0, "tov": 2.0, "fg3m": 2.0, "fgm": 9.0,
            "fga": 18.0, "ftm": 4.0, "fta": 5.0}
    rows = pd.DataFrame([{"espn_player_id": i, "game_date": dt.date(2099, 1, 1), "p_play": p_play, "minutes": 30.0,
                          **line} for i in ids])
    return Projections(rows, "3", pd.Timestamp("2026-12-18T10:00Z"))


def test_apply_projections_sets_lines_and_p_play():
    from fbb.ml import projections as PR
    a, b = player(1, [0]), player(2, [0])
    a.status = "DAY_TO_DAY"
    missing = dl.apply_projections([a, b], fake_proj([1], p_play=0.9), None)
    assert missing == ["P2"] and b.model_p_play is None and b.model_minutes is None
    assert b.play_prob == b.play_prob_on(5, 4) == 1.0                         # blend: PLAY_PROB on every day
    assert a.line[dl.PTS] == 25.0 and a.line[dl.TPM] == 2.0 and a.line[dl.TPA] == pytest.approx(2.8)   # 3PA: blend
    assert a.model_minutes == 30.0
    assert a.play_prob == a.play_prob_on(5, 4) == league.PLAY_PROB["DAY_TO_DAY"]   # the tag caps the model's 0.9
    a.status = "ACTIVE"
    today, later = PR.p_play_days(0.9, "ACTIVE", league.PLAY_PROB, 1.0, minutes=30.0)
    assert a.play_prob == a.play_prob_on(4, 4) == today and a.play_prob_on(5, 4) == later
    assert a.play_prob_on(4, None) == later                                   # a preview: every day is later
    a.status = "OUT"
    assert a.play_prob == 0.0 and 0 < a.play_prob_on(5, 4) < 0.5              # OUT: 0 today, a small chance later
    a.avail = 0.4
    assert a.play_prob == a.play_prob_on(5, 4) == 0.4                         # --avail wins on every day
    a.avail, a.slot = None, dl.IR
    assert a.play_prob == a.play_prob_on(5, 4) == 0.0                         # IR slot: 0 on every day


def test_plan_gives_todays_games_the_same_day_chance():
    """A Gordon-like ACTIVE player (model 0.34, 30 projected minutes) is likelier to play today than later."""
    g = player(1, [0])
    g.model_p_play, g.model_minutes, g.games = 0.34, 30.0, {4: {}, 5: {}}
    lineups, _ = dl.plan([g], [4, 5], [0], lambda p: 1.0, allow_empty=False, today=4)
    (p0, today), (p1, later) = lineups[0][0], lineups[1][0]
    assert p0 is p1 is g and today == pytest.approx(0.814, abs=0.002) and later == pytest.approx(0.688, abs=0.002)
    preview, _ = dl.plan([g], [4, 5], [0], lambda p: 1.0, allow_empty=False, today=None)
    assert [x[0][1] for x in preview] == [later, later]


def test_report_with_model_projections_and_fallback_names():
    ids = [100 + i for i in range(7)] + [200 + i for i in range(8)]       # Mine Hurt (107) has no rows
    md, summary = dl.build(FakeLive(), team_id=4, proj=fake_proj(ids), proj_note="model fbb-projection v3",
                           now=BEFORE_TIP)
    assert md is not None, summary
    assert summary["projections"] == "model fbb-projection v3" and summary["blend_players"] == ["Mine Hurt"]
    assert "_Projections: model fbb-projection v3; blend for Mine Hurt._" in md
    _, blend = dl.build(FakeLive(), team_id=4, now=BEFORE_TIP)
    assert blend["projections"] == "blend" and blend["blend_players"] == []


def test_load_projections_falls_back_with_a_warning(capsys):
    assert dl.load_projections("blend") == (None, "blend (--proj blend)")
    p, note = dl.load_projections("model", load=lambda: (None, "ml.player_projections unavailable (OperationalError)"))
    assert p is None and note.startswith("blend (fallback") and "falling back" in capsys.readouterr().err


def test_solve_keeps_the_best_plan_when_releveraging_backfires(monkeypatch):
    """Re-planning by leverage can swing to a worse plan (a big lead makes counting stats
    worth ~0, so it benches everyone). solve must report the best plan it tried, not the last."""
    me = player(1, [0], pts=30, reb=10, ast=8, tpm=3, stl=2, blk=1, to=1, fgm=11, fga=20, ftm=5, fta=6)
    opp = player(9, [0], pts=10, reb=3, ast=2, tpm=1, stl=0.5, blk=0.2, to=3, fgm=4, fga=11, ftm=1, fta=2)
    for x in (me, opp):
        x.games = {sp: {} for sp in (1, 2, 3)}
    week = dl.Week(season=SEASON, today=1, days=[1, 2, 3], cats=CATS, reverse={dl.TO}, slots=[11],
                   me={}, opp={}, my_team={}, opp_team={}, matchup_period=2)
    scale = dl.generic_scaler([me, opp], CATS, {dl.TO})
    gen = lambda x: dl.generic_value(x, CATS, {dl.TO}, scale) + 10.0   # noqa: E731
    opp_lineups, _ = dl.plan([opp], week.days, week.slots, gen, allow_empty=False)

    real_plan = dl.plan
    def benching_plan(players, days, slots, value_fn, allow_empty, **kw):
        if allow_empty:                                   # every leverage re-plan benches everyone
            return [[] for _ in days], [{} for _ in days]
        return real_plan(players, days, slots, value_fn, allow_empty, **kw)
    monkeypatch.setattr(dl, "plan", benching_plan)

    base = dl.solve(week, [me], opp_lineups, scale)
    assert base.win > 0.9
    assert all(len(day) == 1 for day in base.lineups)    # the full lineup, not the empty one


def test_totals_prefer_the_live_score():
    """cumulativeScore leaves out today's games; the live score has them (build() then doesn't simulate them)."""
    side = {"cumulativeScore": {"scoreByStat": {"0": {"score": 267}}},
            "cumulativeScoreLive": {"scoreByStat": {"0": {"score": 343}}}}
    assert dl.totals(side)[0] == 343
    assert dl.totals({"cumulativeScore": {"scoreByStat": {"0": {"score": 267}}}})[0] == 267


def test_games_that_have_tipped_are_locked_not_planned():
    """An hour after NBA team 1's game tips: its players can't be moved. A benched one gets no "move in", and the
    starters in it keep their slots (shown as locked, never "move to bench")."""
    live = FakeLive()
    live._league["teams"][0]["roster"]["entries"][3]["lineupSlotId"] = 12      # Mine 3 (team 1) on the bench
    now = dl.datetime.fromtimestamp(TIP + 3600, tz=dl.timezone.utc)
    md, summary = dl.build(live, team_id=4, now=now)
    start = md.split("## Start today")[1].split("## ")[0]
    assert "move in" not in start and "start Mine 3" not in summary["moves"]
    assert "| PG | Mine 0 | started | locked in on ESPN |" in start                # team 1, in PG
    assert "| UT | Mine 6 | started | locked in on ESPN |" in start
    assert "Mine 0" not in start.split("**Move to bench:**")[-1] if "**Move to bench:**" in start else True
    assert "5 slots empty" in start                  # 7 slots, 2 locked starters, nobody else plays today
    # before the tip, the same roster plans Mine 3 in and nobody is locked
    md, summary = dl.build(FakeLive(), team_id=4, now=BEFORE_TIP)
    assert "locked in on ESPN" not in md


def test_a_locked_starter_without_a_stat_line_still_holds_his_slot():
    """A call-up with no stats yet isn't a Player (make_player drops him), but once his game tips he holds his slot."""
    live = FakeLive()
    entries = live._league["teams"][0]["roster"]["entries"]
    entries[2]["lineupSlotId"] = 12                       # Mine 2 (SF) to the bench; the call-up takes SF
    entries[3]["lineupSlotId"] = 12                       # Mine 3 (team 1) on the bench, as above
    entries.append({"lineupSlotId": 2, "playerPoolEntry": {"player": {
        "id": 199, "fullName": "Call Up", "proTeamId": 1, "eligibleSlots": [2, 11, 12, 13], "stats": []}}})
    md, _ = dl.build(live, team_id=4, now=dl.datetime.fromtimestamp(TIP + 3600, tz=dl.timezone.utc))
    start = md.split("## Start today")[1].split("## ")[0]
    assert "4 slots empty" in start                       # PG, UT and the call-up's SF are held
    assert "under way" in start                           # the live-score note
