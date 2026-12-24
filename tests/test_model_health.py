"""analysis/model_health.py (the dashboard's Model health tab). Offline: made-up served projections and box scores."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import model_health as mh  # noqa: E402
from fbb.ml.score import STATS, compare_frame  # noqa: E402

WEEKS = pd.DataFrame({"matchup_period": [9, 10, 11],
                      "first_day": ["2026-12-14", "2026-12-21", "2026-12-28"],
                      "last_day": ["2026-12-20", "2026-12-27", "2027-01-03"]})


def frames(days, model_err=None, v0_err=2.0, players=4):
    """Served rows (model '3' and 'v0') and box scores for `days`: player i plays every game for 30 minutes and
    10 of each stat. model_err: day -> minutes error of the model (v0's is v0_err), so who wins is set per day."""
    proj, act = [], []
    for d in days:
        for i in range(players):
            team = "AAA" if i % 2 else "BBB"
            act.append({"nba_player_id": i, "team": team, "game_date": d, "minutes": "30"} | {s: 10.0 for s in STATS})
            for v, err in (("3", (model_err or {}).get(d, 1.0)), ("v0", v0_err)):
                proj.append({"nba_player_id": i, "game_date": d, "model_version": v, "team": team, "p_play": 0.9,
                             "minutes": 30 + err} | {s: 10.0 for s in STATS})
    return pd.DataFrame(proj), pd.DataFrame(act)


def days(lo, hi):
    return [str(d.date()) for d in pd.date_range(lo, hi)]


def test_windows_follow_espn_weeks_not_weekdays():
    ws = mh.windows(pd.to_datetime(["2026-12-19", "2026-12-20", "2026-12-21", "2026-12-27"]), WEEKS)
    assert [(w["week"], str(w["start"]), str(w["end"]), w["complete"]) for w in ws] == [
        (9, "2026-12-19", "2026-12-20", False),        # served from 12-19 only: partial
        (10, "2026-12-21", "2026-12-27", True)]
    odd = pd.DataFrame({"matchup_period": [1], "first_day": ["2026-12-17"], "last_day": ["2026-12-30"]})  # 2-week week
    assert [w["week"] for w in mh.windows(pd.to_datetime(["2026-12-18", "2026-12-25"]), odd)] == [1]


def test_windows_fall_back_to_7_day_buckets_without_weeks():
    ws = mh.windows(pd.to_datetime(days("2026-12-19", "2027-01-02")), pd.DataFrame())
    assert [(w["week"], str(w["start"]), str(w["end"])) for w in ws] == [
        (None, "2026-12-19", "2026-12-25"), (None, "2026-12-26", "2027-01-01"), (None, "2027-01-02", "2027-01-02")]
    assert [w["complete"] for w in ws] == [True, True, False]


def test_build_matches_compare_frame_per_week_and_diff_sign():
    proj, act = frames(days("2026-12-19", "2026-12-27"))
    p = mh.build(proj, act, WEEKS, "2026-12-28", source="ml.player_projections")
    assert p["note"] is None and p["version"] == "3" and len(p["windows"]) == 2
    w10 = p["windows"][1]
    assert w10["week"] == 10 and w10["rows"] == 28 and w10["played"] == 28
    rp, ra = frames(days("2026-12-21", "2026-12-27"))
    ref = compare_frame(rp, ra.assign(minutes=ra["minutes"].astype(float)))
    ref = ref.set_index("model_version")
    for k in mh.METRICS:
        assert w10["metrics"]["model"][k] == pytest.approx(ref.loc["3", k])
        assert w10["metrics"]["diff"][k] == pytest.approx(ref.loc["diff", k])
    assert w10["metrics"]["model"]["mae_minutes"] == pytest.approx(1.0)
    assert w10["metrics"]["diff"]["mae_minutes"] == pytest.approx(-1.0)          # model winning: negative
    assert (str(p["first_date"]), str(p["last_date"])) == ("2026-12-19", "2026-12-27")


def test_build_only_scores_finished_days_with_box_scores():
    proj, act = frames(days("2026-12-19", "2026-12-23"))
    act = act[act["game_date"] != "2026-12-22"]                   # refresh hasn't loaded that day
    p = mh.build(proj, act, WEEKS, "2026-12-23")                  # 12-23 is today: not finished
    assert [(w["week"], str(w["start"]), str(w["end"])) for w in p["windows"]] == [
        (9, "2026-12-19", "2026-12-20"), (10, "2026-12-21", "2026-12-21")]


def test_empty_state():
    p = mh.build(pd.DataFrame(), pd.DataFrame(), WEEKS, "2026-12-19", source="ml.player_projections is empty")
    assert p["windows"] == [] and p["note"] == mh.EMPTY_NOTE and p["version"] is None
    assert p["retrain"]["flag"] is False and p["reference"] is None
    proj, _ = frames(["2026-12-19"])
    p = mh.build(proj, pd.DataFrame(columns=["nba_player_id", "team", "game_date", "minutes", *STATS]), WEEKS,
                 "2026-12-20")
    assert p["windows"] == [] and p["note"] == mh.EMPTY_NOTE
    json.dumps(p, default=str)


def test_load_reports_a_missing_table_as_empty():
    def read(name, **params):
        raise RuntimeError('relation "ml.player_projections" does not exist')
    p = mh.payload(2027, "2026-12-19", read=read)
    assert p["windows"] == [] and p["source"] == "ml.player_projections unavailable (RuntimeError)"

    calls = []

    def read2(name, **params):
        calls.append((name, params))
        return pd.DataFrame(columns=["nba_player_id", "game_date", "model_version", "team"])
    assert mh.payload(2027, "2026-12-19", read=read2)["note"] == mh.EMPTY_NOTE
    assert calls == [("model_health_projections.sql", {"season": 2027, "today": "2026-12-19"})]


def test_retrain_flag_needs_two_consecutive_losing_complete_weeks():
    def week(n, brier, mae, complete=True):
        return {"week": n, "complete": complete, "metrics": {"diff": {"pplay_brier": brier, "mae_minutes": mae}}}
    assert mh.retrain_flag([week(9, -1, 1), week(10, -1, 1)]) == {"flag": True, "metrics": ["mae_minutes"],
                                                                  "weeks": [9, 10]}
    assert mh.retrain_flag([week(9, 1, 1), week(10, 1, -1), week(11, 1, 1)])["metrics"] == ["pplay_brier"]
    assert not mh.retrain_flag([week(9, 1, 1), week(10, -1, -1)])["flag"]           # latest week fine
    assert not mh.retrain_flag([week(10, 1, 1)])["flag"]                            # only one week so far
    assert mh.retrain_flag([week(9, 1, 1), week(10, 1, 1), week(11, -5, -5, complete=False)])["flag"]  # partial ignored
    nodiff = {"week": 10, "complete": True, "metrics": {"diff": None}}
    assert not mh.retrain_flag([week(9, 1, 1), nodiff])["flag"]


def test_build_raises_the_flag_end_to_end():
    d = days("2026-12-14", "2026-12-27")
    proj, act = frames(d, model_err={x: 3.0 for x in d})          # model 3 min off, v0 2 min off: v0 wins
    p = mh.build(proj, act, WEEKS, "2026-12-28")
    assert [w["complete"] for w in p["windows"]] == [True, True]
    assert p["retrain"]["flag"] and "mae_minutes" in p["retrain"]["metrics"]


def test_window_keeps_the_newest_champion_after_a_swap():
    proj, act = frames(days("2026-12-21", "2026-12-23"))
    proj.loc[(proj["game_date"] == "2026-12-23") & (proj["model_version"] == "3"), "model_version"] = "4"
    s = mh.score_window(proj, act, pd.to_datetime(days("2026-12-21", "2026-12-23")))
    assert s["version"] == "4" and s["rows"] == 4


def test_v0_missing_gives_no_diff():
    proj, act = frames(["2026-12-21"])
    p = mh.build(proj[proj["model_version"] != "v0"], act, WEEKS, "2026-12-22")
    m = p["windows"][0]["metrics"]
    assert m["v0"] is None and m["diff"] is None and m["model"]["pplay_brier"] == pytest.approx(0.01)


def test_payload_is_caught_by_the_site_leak_check(tmp_path):
    """dashboard-site.yml fails the build on any published data file that isn't ciphertext: an unencrypted
    model_health.json is caught, the empty one included."""
    sys.path.insert(0, str(ROOT / "tests"))
    import site_leak
    data = site_leak.data_dir(tmp_path)
    proj, act = frames(["2026-12-21"])
    full = mh.build(proj, act, WEEKS, "2026-12-22")
    (data / "model_health.json").write_text(json.dumps(full, default=str), encoding="utf-8")
    (data / "model_health_empty.json").write_text(
        json.dumps(mh.build(pd.DataFrame(), pd.DataFrame(), WEEKS, "2026-12-19"), default=str), encoding="utf-8")
    code, out = site_leak.run(tmp_path)
    assert code == 1 and "model_health.json" in out and "model_health_empty.json" in out
    assert np.isfinite(full["windows"][0]["metrics"]["diff"]["pplay_brier"])
