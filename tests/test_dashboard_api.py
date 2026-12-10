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


def _call(path, token=None):
    """Run the password middleware for one request; returns the status code."""
    import asyncio
    from starlette.requests import Request
    from starlette.responses import JSONResponse
    headers = [(b"authorization", f"Bearer {token}".encode())] if token else []
    req = Request({"type": "http", "method": "GET", "path": path, "headers": headers, "query_string": b""})

    async def call_next(_):
        return JSONResponse({"ok": True})
    return asyncio.run(app.require_password(req, call_next)).status_code


def test_password_gate(monkeypatch):
    import asyncio
    monkeypatch.setattr(app, "PASSWORD", "hoops")
    token = asyncio.run(app.login(app.Login(password="hoops")))["token"]
    assert token == app.auth_token("hoops") and token != "hoops"
    real_sleep = asyncio.sleep
    monkeypatch.setattr(app.asyncio, "sleep", lambda s: real_sleep(0))     # skip the 1.5 s penalty
    with pytest.raises(app.HTTPException) as e:
        asyncio.run(app.login(app.Login(password="nope")))
    assert e.value.status_code == 401
    assert _call("/api/teams") == 401                      # no token
    assert _call("/api/teams", "wrong") == 401
    assert _call("/api/teams", token) == 200
    assert _call("/api/health") == 200 and _call("/api/login") == 200
    assert _call("/assets/index.js") == 200                # the page's code isn't gated, its data is


def test_no_password_means_no_gate(monkeypatch):
    monkeypatch.setattr(app, "PASSWORD", None)
    assert _call("/api/teams") == 200


def test_static_export_caches_identical_espn_requests():
    spec2 = importlib.util.spec_from_file_location("export_static", ROOT / "dashboard" / "export_static.py")
    ex = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(ex)
    calls = []

    class Fake:
        def league_get(self, params=None):
            calls.append(params)
            return {"n": len(calls)}
        season = 2027

    c = ex.CachedRequests(Fake())
    a = c.league_get(params={"view": ["mTeam"], "scoringPeriodId": 52})
    b = c.league_get(params={"scoringPeriodId": 52, "view": ["mTeam"]})     # same request, keys reordered
    d = c.league_get(params={"view": ["mTeam"], "scoringPeriodId": 53})
    assert a is b and a != d and len(calls) == 2
    assert c.season == 2027                                                 # other attributes pass through
