"""dashboard/api/app.py helpers (offline). Skipped where FastAPI isn't installed (slim cloud install)."""
import importlib.util
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dashboard_app", ROOT / "dashboard" / "api" / "app.py")
app = importlib.util.module_from_spec(spec)
sys.modules["dashboard_app"] = app
spec.loader.exec_module(app)


def test_clean_makes_json_safe_values():
    out = app.clean({"a": np.float64(1.5), "b": float("nan"), "c": np.array([1, 2]), "d": np.bool_(True),
                     "e": date(2026, 12, 16), "f": (np.int64(3), math.inf), 7: {"g": None}})
    assert out == {"a": 1.5, "b": None, "c": [1, 2], "d": True, "e": "2026-12-16", "f": [3, None], "7": {"g": None}}


def test_parse_avail():
    assert app.parse_avail(["Darius Garland=0.5", "A=B Name=2"]) == {"Darius Garland": 0.5, "A=B Name": 1.0}
    assert app.parse_avail(None) == {}
    with pytest.raises(app.HTTPException):
        app.parse_avail(["no number"])


def test_cached_runs_once_per_key():
    calls = []
    app._cache.clear()
    assert app.cached(("t", 1), lambda: calls.append(1) or "x") == "x"
    assert app.cached(("t", 1), lambda: calls.append(1) or "y") == "x"
    assert len(calls) == 1
    app._cache.clear()


def test_check_team_accepts_league_teams_only():
    teams = [{"team_id": 1}, {"team_id": 4}]
    assert app.check_team(4, teams) == 4
    with pytest.raises(app.HTTPException) as e:
        app.check_team(99, teams)
    assert e.value.status_code == 404
