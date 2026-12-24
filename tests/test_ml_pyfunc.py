"""fbb.ml.pyfunc: the fbb-projection pyfunc and its serving guard (full-season builds only).

The model is fit on test_ml_models' made-up feature rows (quick); the guard is checked on real features.build
output from test_ml_features' synthetic league (seasons 2024 and 2025), full and date-filtered."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
mlflow = pytest.importorskip("mlflow")

from fbb.ml import features as F  # noqa: E402
from fbb.ml import models as M  # noqa: E402
from fbb.ml import pyfunc as P  # noqa: E402

import test_ml_features as T  # noqa: E402
import test_ml_models as TM  # noqa: E402

FEATS = M.feature_list()


@pytest.fixture(scope="module")
def model():
    d = TM.make_features(seed=3)
    return M.Composite(FEATS, hgb=TM.SMALL).fit(d[d["split"] == "train"])


@pytest.fixture(scope="module")
def built():
    return F.build(T.make_player_games(), T.make_player_seasons(), T.make_positions(), T.CONF)


@pytest.fixture(scope="module")
def openers(built):
    return P.season_openers(built)


def sliced_build(from_day: int, keep_last_season: bool = True) -> pd.DataFrame:
    """features.build on box scores filtered to dates from opening night + from_day (the serving mistake)."""
    pg = T.make_player_games()
    start = T.STARTS[T.SEASON] + dt.timedelta(days=from_day)
    keep = (pg["game_date"] >= start) | ((pg["season"] == T.PREV) & keep_last_season)
    out = F.build(pg[keep], T.make_player_seasons(), T.make_positions(), T.CONF)
    return out[out["season"] == T.SEASON].reset_index(drop=True)


def test_openers_are_each_seasons_first_game(built, openers):
    assert openers == {T.PREV: T.STARTS[T.PREV].isoformat(), T.SEASON: T.STARTS[T.SEASON].isoformat()}


def test_guard_passes_a_full_build_and_its_date_subsets(built, openers):
    for o in (openers, {}):                                   # {}: the Oct 31 fallback only loosens the bound
        assert P.check_serving_input(built, FEATS, o) is built
        for _, rows in built.groupby("game_date"):           # build full seasons, then take the dates
            P.check_serving_input(rows, FEATS, o)


def test_fallback_columns_are_required_only_by_a_model_with_the_fallback(built, openers, model):
    assert P.fallback_columns(model) == M.FALLBACK_COLS                  # fit with the v0 streak fallback (default)
    bare = built.drop(columns=M.FALLBACK_COLS)
    P.check_serving_input(bare, FEATS, openers)                          # a model without one (v1, v2) never asks
    with pytest.raises(ValueError, match="missing columns"):
        P.check_serving_input(bare, FEATS, openers, extra=P.fallback_columns(model))
    assert P.fallback_columns(M.Composite(FEATS)) == []                 # unfit: no fallback lookup yet


@pytest.mark.parametrize("keep_last_season", [True, False])
def test_guard_trips_on_a_date_filtered_build(built, openers, keep_last_season):
    sl = sliced_build(20, keep_last_season)
    # the make inputs restarted at the slice, consistently with the other season-to-date columns ...
    first = sl[sl["game_date"] == sl["game_date"].min()]
    assert (first["mk_szn_fga"] == 0).all() and (first["team_game_no"] == 1).all()
    # ... so the calendar rule is the one that catches it, on every date of the slice
    for _, rows in sl.groupby("game_date"):
        with pytest.raises(ValueError, match="date-filtered"):
            P.check_serving_input(rows, FEATS, openers)
    # the same dates from the full build pass
    full = built[(built["season"] == T.SEASON) & built["game_date"].isin(sl["game_date"])]
    assert len(full) and P.check_serving_input(full, FEATS, openers) is full


def test_calendar_rule_by_hand(built, openers):
    rows = built[built["season"] == T.SEASON].copy()
    days = (rows["game_date"] - pd.Timestamp(T.STARTS[T.SEASON])).dt.days
    limit = P.SERVING_RATE * days - P.SERVING_SLACK + 1            # the lowest team_game_no allowed
    i = days.idxmax()
    ok = rows.loc[[i]].assign(team_game_no=np.ceil(limit[i]))
    P.check_serving_input(ok, FEATS, openers)
    with pytest.raises(ValueError, match="date-filtered"):
        P.check_serving_input(ok.assign(team_game_no=np.ceil(limit[i]) - 1), FEATS, openers)
    # without a recorded opener, day 0 is Oct 31: fewer days, a looser bound
    late = (pd.Timestamp(f"{T.SEASON - 1}-10-31") - pd.Timestamp(T.STARTS[T.SEASON])).days
    P.check_serving_input(ok.assign(team_game_no=np.ceil(limit[i] - P.SERVING_RATE * late)), FEATS, {})


@pytest.mark.parametrize("break_it, match", [
    (lambda d: d.drop(columns="mk_szn_fga"), "missing columns"),
    (lambda d: d.drop(columns="min_ewm"), "missing columns"),
    (lambda d: d.assign(mk_szn_fta=np.nan), "blank season-to-date"),
    (lambda d: d.assign(**{c: 0.0 for c in M.MAKE_HISTORY_COLS}), "disagree"),          # betabin_pct's nan_to_num
    (lambda d: d.assign(mk_szn_fga=0.0, mk_szn_fgm=0.0), "disagree"),
    (lambda d: d.assign(mk_prev_fga=0.0, mk_prev_fgm=0.0), "no last-season attempts"),
    (lambda d: d.assign(mk_prev_fta=np.nan, mk_prev_ftm=np.nan), "blank where prior_gp"),
    (lambda d: d.assign(mk_szn_fgm=d["mk_szn_fga"] + 1), "more makes than attempts"),
])
def test_guard_catches_bad_make_inputs_and_missing_columns(built, openers, break_it, match):
    late = built[(built["season"] == T.SEASON) & (built["games_played_szn"] >= 5) & built["prior_gp"].notna()]
    with pytest.raises(ValueError, match=match):
        P.check_serving_input(break_it(late), FEATS, openers)


def test_guard_catches_make_inputs_from_a_sliced_build(built, openers):
    """Make columns taken from a date-filtered build and joined onto full-build features: rule 2."""
    sl = sliced_build(20)
    keys = ["game_id", "nba_player_id"]
    full = built[built["season"] == T.SEASON].drop(columns=M.MAKE_HISTORY_COLS)
    mixed = full.merge(sl[keys + M.MAKE_HISTORY_COLS], on=keys)
    with pytest.raises(ValueError, match="disagree"):
        P.check_serving_input(mixed, FEATS, openers)


def test_guard_refuses_feature_columns_the_model_lacks(built, openers):
    feats = M.feature_list(("race",))
    with pytest.raises(ValueError, match="another feature version"):
        P.check_serving_input(built, feats, openers)
    P.check_serving_input(built.drop(columns=list(F.FEATURES["race"])), feats, openers)


def test_pyfunc_round_trip_and_guard(tmp_path, model, built, openers):
    """save_model / load_model: same predictions as the Composite on a full build (ints and all); the loaded model
    still raises on a date-filtered build and on a missing column the signature marks optional."""
    mlflow.pyfunc.save_model(str(tmp_path / "m"), python_model=P.CompositePyFunc(model, openers),
                             signature=P.signature(model, built),
                             input_example=P.serving_frame(built, FEATS, P.fallback_columns(model)).head(3),
                             pip_requirements=P.pip_requirements(("scikit-learn", "scipy")))
    loaded = mlflow.pyfunc.load_model(str(tmp_path / "m"))
    got = loaded.predict(built)
    want = model.predict(built, calibrated=True)
    assert list(got.columns) == M.OUTPUTS + M.MINUTES_QCOLS
    pd.testing.assert_frame_equal(got, want)
    with pytest.raises(Exception, match="date-filtered"):
        loaded.predict(sliced_build(20))
    optional = [c["name"] for c in loaded.metadata.get_input_schema().to_dict() if not c.get("required", True)]
    assert "min_ewm" in optional                      # MLflow would pass the frame through without it ...
    with pytest.raises(Exception, match="missing columns"):
        loaded.predict(built.drop(columns="min_ewm"))  # ... the guard doesn't


def test_register_logs_and_registers_without_alias(tmp_path, monkeypatch, model, built):
    import functools

    from fbb.ml import tracking
    monkeypatch.setattr(tracking, "LOCAL_DIR", tmp_path / "mlruns")
    monkeypatch.setattr(tracking, "start_run", functools.partial(tracking.start_run, env={}))   # never the real store
    frame = built.assign(split=built["season"].map({T.PREV: "train", T.SEASON: "valid"}))
    frame = pd.concat([frame, frame[frame["season"] == T.SEASON].assign(split="test")])   # must not be read
    frame.to_parquet(tmp_path / M.CURRENT, index=False)
    seen = []

    def fit(train):
        seen.append(set(train["split"]))
        return model

    monkeypatch.setattr(M, "v0_bar_scored", lambda d, split="valid": (seen.append(set(d["split"])),
                                                       d[d["split"] == "valid"].join(
                                                           model.predict(d[d["split"] == "valid"])
                                                           .assign(minutes=lambda p: p["minutes"] + 1)
                                                           .add_prefix("pred_")))[1])
    out = P.register(tmp_path, boot=20, fit=fit)
    assert seen == [{"train"}, {"train", "valid"}] and out["training_seasons"] == [T.PREV]
    run = mlflow.get_run(out["run_id"])
    assert run.data.tags["training_seasons"] == str(T.PREV) and run.data.tags["feature_version"] == str(F.FEATURE_VERSION)
    assert run.data.tags["git_sha"] is not None and run.data.params["features_run_id"] == "none"
    assert "valid.headline.score_vs_v0_bar" in run.data.metrics
    client = mlflow.MlflowClient()
    mv = client.get_model_version(P.MODEL_NAME, out["version"])
    assert mv.run_id == out["run_id"] and not client.get_registered_model(P.MODEL_NAME).aliases
    loaded = mlflow.pyfunc.load_model(f"models:/{P.MODEL_NAME}/{out['version']}")
    rows = built[built["season"] == T.SEASON]
    pd.testing.assert_frame_equal(loaded.predict(rows), model.predict(rows))


def test_main_dispatches_register(monkeypatch):
    got = {}
    monkeypatch.setattr(P, "register", lambda d, boot, do_register: got.update(boot=boot, reg=do_register))
    M.main(["register", "--boot", "7", "--no-register"])
    assert got == {"boot": 7, "reg": False}


# ------------------------------------------------------------------------------------- final test (test season once)

HEAD = "a" * 40
CLEAN = {"git_sha": HEAD, "git_branch": "main", "git_dirty": "false"}


def model_tags(**kw):
    return {"git_sha": HEAD, "git_dirty": "false", "feature_version": str(F.FEATURE_VERSION), **kw}


def test_check_finalist_needs_a_clean_tree_and_a_model_from_head():
    P.check_finalist(model_tags(), CLEAN)                                # passes
    bad = [(model_tags(), {**CLEAN, "git_dirty": "true"}, "uncommitted"),
           (model_tags(), {**CLEAN, "git_sha": ""}, "git state unavailable"),
           (model_tags(git_sha="b" * 40), CLEAN, "logged from bbbbbbbb, HEAD is aaaaaaaa"),
           (model_tags(git_dirty="true"), CLEAN, "dirty tree"),
           ({k: v for k, v in model_tags().items() if k != "git_dirty"}, CLEAN, "dirty tree"),   # untagged = dirty
           (model_tags(feature_version="6"), CLEAN, "features v6")]
    for tags, git, msg in bad:
        with pytest.raises(RuntimeError, match=msg):
            P.check_finalist(tags, git)


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A local MLflow store in tmp_path (never the real one) and a helper that registers a version whose run
    carries the given tags."""
    import functools

    from fbb.ml import tracking
    monkeypatch.setattr(tracking, "LOCAL_DIR", tmp_path / "mlruns")
    monkeypatch.setattr(tracking, "start_run", functools.partial(tracking.start_run, env={}))
    tracking.configure(env={})
    monkeypatch.delenv("MLFLOW_EXPERIMENT_ID", raising=False)
    mlflow.set_experiment("Default")        # an earlier test's active experiment id doesn't exist in this store
    client = mlflow.MlflowClient()

    def version(**tags):
        with mlflow.start_run(tags=model_tags(**tags)) as r:
            pass
        if not client.search_registered_models(f"name = '{P.MODEL_NAME}'"):
            client.create_registered_model(P.MODEL_NAME)
        return int(client.create_model_version(P.MODEL_NAME, f"runs:/{r.info.run_id}/model", r.info.run_id).version)
    return client, version


def test_final_test_scores_the_test_season_once(tmp_path, monkeypatch, store, model, built):
    client, version = store
    v = version()
    frame = built.assign(split=built["season"].map({T.PREV: "train", T.SEASON: "valid"}))
    frame = pd.concat([frame, frame[frame["season"] == T.SEASON].assign(split="test")], ignore_index=True)
    frame.to_parquet(tmp_path / M.CURRENT, index=False)
    seen = []

    def bar(d, split="valid"):          # v0 stand-in: the model's line with 1 more minute (so the model wins)
        seen.append((set(d["split"]), split))
        rows = d[d["split"] == split]
        return rows.join(model.predict(rows).assign(minutes=lambda p: p["minutes"] + 1).add_prefix("pred_"))
    monkeypatch.setattr(M, "v0_bar_scored", bar)
    loaded = []
    out = P.final_test(v, tmp_path, client=client, git=CLEAN, load=lambda ver: loaded.append(ver) or model)
    assert loaded == [v] and seen == [({"train", "valid", "test"}, "test")]
    assert out["report"]["table"]["n"].max() <= (frame["split"] == "test").sum()
    assert out["passes"] == bool(out["score_vs_v0_bar"]["hi"] < 0)
    run = mlflow.get_run(out["run_id"])
    assert run.data.tags[P.FINAL_TAG] == str(v) and run.data.tags["test_season_read"] == "yes"
    assert run.data.tags["model_run_id"] == client.get_model_version(P.MODEL_NAME, str(v)).run_id
    assert "test.headline.score_vs_v0_bar_hi" in run.data.metrics and "gate.passes" in run.data.metrics
    assert run.data.params["boot"] == "1000" and run.data.params["model_version"] == str(v)
    with pytest.raises(RuntimeError, match="already has a finished"):       # once per finalist
        P.final_test(v, tmp_path, client=client, git=CLEAN, load=lambda ver: model)
    model_run = run.data.tags["model_run_id"]
    again = int(client.create_model_version(P.MODEL_NAME, f"runs:/{model_run}/model", model_run).version)
    with pytest.raises(RuntimeError, match="already has a finished"):       # same model under a new version number
        P.finalist_guard(again, P.FINAL_EXPERIMENT, client, CLEAN)
    client.set_terminated(out["run_id"], status="FAILED")                    # a crashed run may be rerun
    assert P.finalist_guard(v, P.FINAL_EXPERIMENT, client, CLEAN)
    assert P.finalist_guard(again, P.FINAL_EXPERIMENT, client, CLEAN)


def test_final_test_refuses_before_reading_anything(tmp_path, store):
    client, version = store
    stale, dirty = version(git_sha="b" * 40), version(git_dirty="true")
    nothing = tmp_path / "no-such-dir"                                       # reading features would fail differently
    for v, git in ((stale, CLEAN), (dirty, CLEAN), (version(), {**CLEAN, "git_dirty": "true"})):
        with pytest.raises(RuntimeError, match="refusing to read the test season"):
            P.final_test(v, nothing, client=client, git=git, load=lambda ver: pytest.fail("loaded the model"))


def test_main_dispatches_final_test(monkeypatch):
    got = {}
    monkeypatch.setattr(P, "final_test", lambda v, d: got.update(version=v))
    M.main(["final-test", "--version", "3"])
    assert got == {"version": 3}
    with pytest.raises(SystemExit):
        M.main(["final-test"])                                               # the version is required


def test_untracked_files_block_only_under_code_dirs():
    status = "\n".join([
        "?? notebooks/shot_chart.ipynb",          # someone's local notebook: ignored
        "?? data/ml/features_v7.parquet",
        "?? scratch.py",
        "?? src/fbb/ml/new_thing.py",              # importable: blocks
        "?? tests/test_new.py", "?? sql/analysis/x.sql", "?? analysis/y.py",
        " M README.md",                            # tracked change anywhere: blocks
        "M  notebooks/losers.ipynb",
        "R  src/a.py -> src/b.py",
    ])
    assert P.blocking_paths(status) == ["src/fbb/ml/new_thing.py", "tests/test_new.py", "sql/analysis/x.sql",
                                        "analysis/y.py", "README.md", "notebooks/losers.ipynb", "src/b.py"]
    assert P.blocking_paths("?? notebooks/shot_chart.ipynb\n") == []
    P.check_finalist(model_tags(), {**CLEAN, "git_dirty": "false", "dirty_paths": []})


def test_finalist_git_state_in_a_real_checkout(tmp_path):
    import subprocess

    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    git("add", "."), git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    (tmp_path / "notebooks").mkdir()
    (tmp_path / "notebooks" / "shot_chart.ipynb").write_text("{}", encoding="utf-8")
    s = P.finalist_git_state(tmp_path)
    assert s["git_dirty"] == "false" and len(s["git_sha"]) == 40
    (tmp_path / "src" / "b.py").write_text("y = 2\n", encoding="utf-8")
    assert P.finalist_git_state(tmp_path)["dirty_paths"] == ["src/b.py"]
