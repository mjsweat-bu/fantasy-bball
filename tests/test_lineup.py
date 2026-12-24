"""analysis/lineup.py: player lines from the served model projections, the blend fallback, lineups on a day in
progress (offline)."""
import datetime as dt
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import lineup as lu  # noqa: E402
from fbb import league  # noqa: E402

from fbb.ml import projections as PR  # noqa: E402
from fbb.ml.projections import Projections  # noqa: E402

SEASON = 2027
DAY = dt.date(2026, 12, 18)


def entry(pid, name, injury="ACTIVE", slot=0, pts=10.0):
    avg = {lu.STAT_ID[c]: v for c, v in zip(lu.LINE, [pts, 4, 3, 1, 0.5, 1, 1.5, 4, 9, 2, 2.5])}
    stats = [{"seasonId": SEASON, "statSourceId": 0, "statSplitTypeId": 0, "averageStats": avg, "stats": {"42": 10}}]
    return {"lineupSlotId": slot, "playerPoolEntry": {"player": {
        "id": pid, "fullName": name, "proTeamId": 1, "injuryStatus": injury, "eligibleSlots": [0, 11],
        "stats": stats}}}


def proj():
    line = {"pts": 30.0, "reb": 5.0, "ast": 4.0, "stl": 1.0, "blk": 1.0, "tov": 2.0, "fg3m": 3.0, "fgm": 11.0,
            "fga": 10.0, "ftm": 5.0, "fta": 6.0}                       # fgm > fga on purpose: capped
    rows = pd.DataFrame([{"espn_player_id": 1, "game_date": DAY, "p_play": 0.8, "minutes": 34.0, **line},
                         {"espn_player_id": 2, "game_date": DAY, "p_play": 0.9, "minutes": 30.0, **line}])
    return Projections(rows, "3", pd.Timestamp("2026-12-18T10:00Z"))


def test_roster_takes_model_lines_and_falls_back_per_player():
    team = {"roster": {"entries": [entry(1, "Model Guy"), entry(2, "Hurt Guy", injury="DAY_TO_DAY"),
                                   entry(3, "Blend Guy", pts=12.0), entry(1, "On IR", slot=lu.IR_SLOT),
                                   entry(1, "Out Guy", injury="OUT")]}}
    r = {p["name"]: p for p in lu.roster(team, SEASON, {}, proj(), DAY, today=DAY)}
    m = r["Model Guy"]
    today, later = PR.p_play_days(0.8, "ACTIVE", league.PLAY_PROB, 1.0, minutes=34.0)   # his row: p 0.8, 34 min
    assert m["source"] == "model" and m["line"][lu.I["PTS"]] == 30.0
    assert (m["p_today"], m["p_later"]) == (today, later) and m["p_play"] == today > later   # target day = today
    assert m["line"][lu.I["FGM"]] == m["line"][lu.I["FGA"]] == 10.0
    hurt = r["Hurt Guy"]                                                 # DTD caps the model's 0.9 on every day
    assert hurt["p_play"] == hurt["p_today"] == hurt["p_later"] == league.PLAY_PROB["DAY_TO_DAY"]
    assert r["Blend Guy"]["source"] == "blend" and r["Blend Guy"]["line"][lu.I["PTS"]] == 12.0
    assert r["Blend Guy"]["p_today"] == r["Blend Guy"]["p_later"] == league.PLAY_PROB["ACTIVE"]
    assert r["On IR"]["p_today"] == r["On IR"]["p_later"] == r["On IR"]["p_play"] == 0.0        # IR never plays
    tomorrow = {p["name"]: p for p in lu.roster(team, SEASON, {}, proj(), DAY, today=DAY - dt.timedelta(days=1))}
    assert tomorrow["Model Guy"]["p_play"] == later                     # a target day after today: the later P
    out = tomorrow["Out Guy"]                                            # but OUT is never a pick for a lineup day
    assert out["p_play"] == out["p_today"] == 0.0 < out["p_later"]        # he can come back in the rest-of-week sims
    blend = {p["name"]: p for p in lu.roster(team, SEASON, {}, None, DAY)}
    assert blend["Model Guy"]["source"] == "blend" and blend["Model Guy"]["line"][lu.I["PTS"]] == 10.0
    over = lu.roster(team, SEASON, {"Model Guy": 0.3}, proj(), DAY, today=DAY)[0]     # --avail wins on every day
    assert over["p_play"] == over["p_today"] == over["p_later"] == 0.3


def test_sim_team_plays_todays_p_today_and_the_later_p_after(monkeypatch):
    """A Gordon-like ACTIVE player (model 0.34, 30 projected minutes) plays more often today than later in the week."""
    monkeypatch.setattr(lu, "draw", lambda rng, lam: np.array(lam, float))   # each starter adds exactly his line
    p_today, p_later = PR.p_play_days(0.34, "ACTIVE", league.PLAY_PROB, 1.0, minutes=30)
    gordon = {"pro": 1, "p_play": p_today, "p_today": p_today, "p_later": p_later, "line": np.ones(len(lu.LINE)),
              "elig": {"PF", "C"}}
    sim = lambda day: lu.sim_team(np.random.default_rng(3), [gordon], np.ones(1), [day], lambda pro, d: True,
                                  20000, today=5)[:, 0].mean()       # noqa: E731
    assert sim(5) == pytest.approx(p_today, abs=0.01) and sim(6) == pytest.approx(p_later, abs=0.01)
    assert p_today - p_later > 0.1


def test_analyze_reads_the_tags_day_from_the_clock(monkeypatch):
    R = run_analyze(monkeypatch, FakeESPN(*locked_rosters()))
    assert R["same_day"] == R["target"] == SP                # the target day is today (NOW): it gets today's P


def test_load_projections_falls_back_to_the_blend(capsys):
    assert lu.load_projections("blend") == (None, "blend (--proj blend)")
    p, note = lu.load_projections("model", load=lambda: (None, "ml.player_projections is stale (40 h)"))
    assert p is None and "fallback" in note and "stale" in capsys.readouterr().err
    pr = proj()
    p, note = lu.load_projections("model", load=lambda: (pr, pr.label))
    assert p is pr and note.startswith("model fbb-projection v3")


# ---------------------------------------------------------------- locked starters and playoff byes (fake ESPN)
NOW = dt.datetime(2026, 12, 22, 20, 0, tzinfo=lu.ET)    # 8 PM ET: pro teams 1 and 3 tipped at 7, teams 2 and 4 play at 10
SP = 10


class FixedNow(dt.datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW if tz is None else NOW.astimezone(tz)


def fake_player(pid, pro_team, slot, pts, elig=(0, 1, 2, 3, 4, 11)):
    avg = {lu.STAT_ID[c]: v for c, v in zip(lu.LINE, [pts, pts / 4, pts / 6, pts / 20, pts / 40, pts / 12, pts / 13,
                                                      pts / 2.4, pts / 1.1, pts / 9, pts / 7])}
    stats = [{"seasonId": SEASON, "statSourceId": 0, "statSplitTypeId": 0, "averageStats": avg, "stats": {"42": 20}}]
    return {"lineupSlotId": slot, "playerPoolEntry": {"player": {
        "id": pid, "fullName": f"P{pid}", "proTeamId": pro_team, "injuryStatus": "ACTIVE",
        "eligibleSlots": list(elig), "stats": stats}}}


class FakeESPN:
    """One scoring period (SP, on NOW's date); fantasy team 4 (me) plays team 2 in week 1."""

    def __init__(self, mine, theirs, schedule_extra=()):
        ms = lambda h: int(dt.datetime(2026, 12, 22, h, tzinfo=lu.ET).timestamp() * 1000)
        g7 = {"id": 100, "date": ms(19), "homeProTeamId": 1, "awayProTeamId": 3}
        g10 = {"id": 101, "date": ms(22), "homeProTeamId": 2, "awayProTeamId": 4}
        self.pro = [{"id": k, "abbrev": f"T{k}", "proGamesByScoringPeriod": {str(SP): [g7 if k in (1, 3) else g10]}}
                    for k in (1, 2, 3, 4)]
        score = {"cumulativeScoreLive": {"scoreByStat": {s: {"score": 50.0} for s in lu.STAT_ID.values()}}}
        self.schedule = [*schedule_extra,
                         {"matchupPeriodId": 1, "home": {"teamId": 4, **score}, "away": {"teamId": 2, **score}}]
        self.teams = [{"id": 4, "roster": {"entries": mine}}, {"id": 2, "roster": {"entries": theirs}}]

    def get(self, params=None):
        return {"settings": {"proTeams": self.pro}}

    def league_get(self, params=None):
        if "mStatus" in params.get("view"):
            return {"scoringPeriodId": SP, "status": {"finalScoringPeriod": SP, "currentMatchupPeriod": 1},
                    "teams": [{"id": 4, "name": "Me"}, {"id": 2, "name": "Opp"}]}
        return {"schedule": self.schedule, "teams": self.teams}


def run_analyze(monkeypatch, espn, team=4, sims=300):
    monkeypatch.setattr(lu, "datetime", FixedNow)
    monkeypatch.setattr(lu.config, "current_season", lambda: SEASON)
    monkeypatch.setattr(lu, "client", lambda season: espn)
    monkeypatch.setattr(lu, "matchup_period_for_day", lambda req, sp: 1)
    return lu.analyze(team, NOW.date(), sims=sims)


def locked_rosters():
    """Me: P1-P3 started in PG, SG and UT on pro team 1 (tipped); P10-P16 on the bench, pro team 2 (still to play)."""
    mine = [fake_player(1, 1, 0, 20), fake_player(2, 1, 1, 18), fake_player(3, 1, 11, 16)] + \
           [fake_player(10 + i, 2, lu.BENCH_SLOT, 22 - i) for i in range(7)]
    theirs = [fake_player(30 + i, 4, [0, 1, 2, 3, 4, 11, 11][i], 12 + i) for i in range(7)]
    return mine, theirs


def test_legal_and_best_starters_use_only_the_given_slots():
    ps = [{"elig": {"PG"}}, {"elig": {"C"}}, {"elig": {"PG", "SG"}}]
    assert lu.legal(ps, ["SF", "PF", "C", "UT", "UT"]) == ["UT", "C", "UT"]
    assert lu.legal(ps, ["SF", "PF", "C", "UT"]) is None                  # two guards, one UT left
    assert sorted(lu.best_starters(ps, np.array([3.0, 2.0, 1.0]), np.ones(3, bool), ["C", "UT"])) == [0, 1]
    assert len(lu.best_starters(ps, np.array([3.0, 2.0, 1.0]), np.ones(3, bool), [])) == 0


def test_sim_team_starts_players_only_in_the_free_slots(monkeypatch):
    monkeypatch.setattr(lu, "draw", lambda rng, lam: np.array(lam, float))   # each starter adds exactly his line
    players = [{"pro": 1, "p_play": 1.0, "line": np.ones(len(lu.LINE)), "elig": {"PG", "SG", "SF", "PF", "C"}}
               for _ in range(9)]
    args = (players, np.arange(9.0), [1], lambda pro, d: True, 20)
    assert (lu.sim_team(np.random.default_rng(0), *args) == 7).all()
    assert (lu.sim_team(np.random.default_rng(0), *args, free=lambda d: ["C", "UT"]) == 2).all()


def test_locked_starters_keep_their_slots(monkeypatch):
    R = run_analyze(monkeypatch, FakeESPN(*locked_rosters()))
    assert sorted(p["name"] for p in R["locked"]) == ["P1", "P2", "P3"]
    assert sorted(R["free"]) == ["C", "PF", "SF", "UT"]
    assert len(R["best"]["set"]) == 4 and sorted(R["best"]["slots"]) == sorted(R["free"])
    assert all(len(e["set"]) <= 4 for e in R["evals"])


def test_playoff_byes_dont_break_the_matchup_lookup(monkeypatch):
    mine, theirs = locked_rosters()
    bye = {"matchupPeriodId": 1, "home": {"teamId": 9}}                   # another team's bye, listed first
    R = run_analyze(monkeypatch, FakeESPN(mine, theirs, schedule_extra=[bye]))
    assert R["opp_id"] == 2
    with pytest.raises(lu.LineupError, match="bye"):
        run_analyze(monkeypatch, FakeESPN(mine, theirs, schedule_extra=[bye]), team=9)


def test_a_locked_starter_without_a_stat_line_still_holds_his_slot(monkeypatch):
    """roster() leaves out a call-up with no stats yet, but once his game tips he holds his slot."""
    mine, theirs = locked_rosters()
    mine.append({"lineupSlotId": 2, "playerPoolEntry": {"player": {
        "id": 99, "fullName": "Call Up", "proTeamId": 1, "injuryStatus": "ACTIVE", "eligibleSlots": [2, 11],
        "stats": []}}})
    R = run_analyze(monkeypatch, FakeESPN(mine, theirs))
    assert "Call Up" not in [p["name"] for p in R["mine"]]
    assert sorted(R["free"]) == ["C", "PF", "UT"]
    assert len(R["best"]["set"]) <= 3


def test_a_bench_player_who_fits_no_open_slot_is_left_out(monkeypatch):
    """Late in the day a player can still have a game while every slot he fits is held by a starter whose game has begun."""
    C, PG = (4, 11), (0, 11)
    mine = [fake_player(1, 1, 4, 20, C), fake_player(2, 1, 11, 18), fake_player(3, 1, 11, 16),     # C, UT, UT have tipped
            fake_player(10, 2, lu.BENCH_SLOT, 22, C), fake_player(11, 2, lu.BENCH_SLOT, 14, PG)]
    theirs = locked_rosters()[1]
    R = run_analyze(monkeypatch, FakeESPN(mine, theirs))
    assert R["no_slot"] == [p for p in R["mine"] if p["name"] == "P10"]
    assert [R["cands"][j]["name"] for j in R["best"]["set"]] == ["P11"] and R["best"]["slots"] == ["PG"]
    with pytest.raises(lu.LineupError, match=r"is set: .*P10.* fits an open slot"):               # nobody left to decide on
        run_analyze(monkeypatch, FakeESPN(mine[:4], theirs))


def test_random_game_nights_give_a_lineup_or_a_reason(monkeypatch, capsys):
    """Any mix of positions, injuries, slots and tipped games gives a lineup, or a LineupError that says why not."""
    positions = [(0,), (1,), (2,), (3,), (4,), (0, 1), (1, 2), (2, 3), (3, 4), (4,)]

    def side(r, base, pro_teams):
        slots, out = [0, 1, 2, 3, 4, 11, 11], []
        for i in range(r.randint(3, 11)):
            elig = r.choice(positions)
            slot = next((s for s in slots if s in elig or s == 11), None) if r.random() < 0.75 else None
            if slot is not None:
                slots.remove(slot)
            e = fake_player(base + i, r.choice(pro_teams), r.choice([12, 12, 13]) if slot is None else slot, r.uniform(2, 28), (*elig, 11))
            e["playerPoolEntry"]["player"]["injuryStatus"] = r.choice(["ACTIVE", "ACTIVE", "ACTIVE", "OUT", "DAY_TO_DAY", None])
            out.append(e)
        return out

    lineups = 0
    for seed in range(40):
        r = random.Random(seed)
        mine, theirs = side(r, 1, r.choice([[1, 3, 1, 3, 1, 3, 2], [1, 3, 2, 4]])), side(r, 40, [1, 2, 3, 4, 5])
        try:
            R = run_analyze(monkeypatch, FakeESPN(mine, theirs), sims=40)
        except lu.LineupError as e:
            assert str(e)
            continue
        lineups += 1
        lu.report(R)
        assert set(R["best"]["slots"]) <= set(R["free"]) and len(R["best"]["set"]) <= len(R["free"])
        assert not {p["name"] for p in R["no_slot"]} & {p["name"] for p in R["cands"]}
    assert 10 < lineups < 40                                    # both outcomes are covered
