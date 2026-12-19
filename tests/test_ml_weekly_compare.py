"""fbb.ml.score.weekly_compare (each finished fantasy week's live comparison, logged to MLflow once by fbb.refresh),
the champion-change filter and compare_frame's empty case, offline: a fake MLflow client, hand-made Model health
payloads and stand-ins for the box-score date and the run logger."""
import datetime as dt
from types import SimpleNamespace

import pandas as pd
import pytest

from fbb.ml import score as S

D = dt.date


class FakeClient:
    def __init__(self, windows=(), experiment=True):
        self.windows, self.experiment, self.filters = list(windows), experiment, []

    def get_experiment_by_name(self, name):
        assert name == S.LIVE_EXPERIMENT
        return SimpleNamespace(experiment_id="1") if self.experiment else None

    def search_runs(self, ids, filter_string=""):
        self.filters.append(filter_string)
        return [SimpleNamespace(data=SimpleNamespace(tags={"kind": "live", **({"window": w} if w else {})}))
                for w in self.windows]


def win(week, first, last, complete=True):
    return {"week": week, "first_day": first, "last_day": last, "start": first, "end": last, "complete": complete,
            "version": "3", "rows": 10, "played": 8,
            "metrics": {"model": {"pplay_brier": 0.1}, "v0": {"pplay_brier": 0.12}, "diff": {"pplay_brier": -0.02}}}


W9 = win(9, D(2026, 12, 19), D(2026, 12, 20), complete=False)      # served from Saturday only: partial
W10 = win(10, D(2026, 12, 21), D(2026, 12, 27))
W11 = win(11, D(2026, 12, 28), D(2027, 1, 3))


def run(windows, client, newest, note=None):
    logged = []
    out = S.weekly_compare(D(2027, 1, 5), client, payload={"windows": windows, "note": note},
                           newest=lambda: newest, log=logged.append)
    return out, [S.window_tag(w) for w in logged]


def test_logs_complete_weeks_not_yet_logged_and_catches_up():
    out, logged = run([W9, W10, W11], FakeClient(windows=["week 10", None]), D(2027, 1, 4))
    assert logged == ["week 11"] and out == "logged week 11"
    out, logged = run([W9, W10, W11], FakeClient(experiment=False), D(2027, 1, 4))
    assert logged == ["week 10", "week 11"]


def test_a_week_waits_for_a_box_score_after_its_last_game_day():
    out, logged = run([W10, W11], FakeClient(), D(2027, 1, 3))      # Sunday's late games may still be on
    assert logged == ["week 10"]
    out, logged = run([W10], FakeClient(), None)
    assert logged == [] and "no finished week" in out


def test_partial_weeks_and_empty_payloads_log_nothing():
    out, logged = run([W9], FakeClient(), D(2027, 1, 4))
    assert logged == [] and "no finished week" in out
    out, logged = run([], FakeClient(), D(2027, 1, 4), note="Live data starts with 2026-12-19 games")
    assert logged == [] and "Live data starts" in out


def test_everything_already_logged():
    client = FakeClient(windows=["week 10", "week 11"])
    out, logged = run([W10, W11], client, D(2027, 1, 4))
    assert logged == [] and out == "week 11 already logged"
    assert "tags.kind = 'live'" in client.filters[0] and "FINISHED" in client.filters[0]


def test_window_tag_falls_back_to_dates():
    assert S.window_tag(W10) == "week 10"
    assert S.window_tag(win(None, D(2027, 2, 15), D(2027, 2, 21))) == "days 2027-02-15..2027-02-21"


def test_newest_champion_keeps_one_model_next_to_v0(capsys):
    day = pd.to_datetime
    proj = pd.DataFrame({"game_date": day(["2027-01-01"] * 2 + ["2027-01-02"] * 2),
                         "model_version": ["3", "v0", "4", "v0"], "nba_player_id": 1})
    out = S.newest_champion(proj)
    assert list(out["model_version"]) == ["4", "v0"] and set(out["game_date"]) == {day("2027-01-02")}
    assert "changed" in capsys.readouterr().out
    one = proj.iloc[:2]
    assert S.newest_champion(one).equals(one)


def test_compare_frame_with_no_common_rows_is_empty():
    proj = pd.DataFrame({"nba_player_id": [1, 1], "team": "BOS", "game_date": ["2027-01-01", "2027-01-02"],
                         "model_version": ["3", "4"]})
    actual = pd.DataFrame({"nba_player_id": [1, 1], "team": "BOS", "game_date": ["2027-01-01", "2027-01-02"],
                           "minutes": 30.0, **{s: 1.0 for s in S.STATS}})
    assert S.compare_frame(proj, actual).empty


def test_refresh_never_fails_on_the_compare(monkeypatch, capsys):
    pytest.importorskip("nba_api")      # fbb.refresh imports the loaders; not in the slim install
    from fbb import refresh

    def boom():
        raise RuntimeError("no MLflow store")
    monkeypatch.setattr(S, "weekly_compare", boom)
    refresh.weekly_compare()
    assert "WARN  weekly compare skipped: RuntimeError: no MLflow store" in capsys.readouterr().out
