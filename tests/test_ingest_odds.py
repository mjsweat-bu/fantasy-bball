"""fbb.ingest_odds: pick the season's book item from ESPN's /odds response, slim it, and read the lines.
Offline: trimmed copies of real responses (game 401585184, NO @ DAL 2024-01-15; game 401360137, 2022),
no database, no network."""
import pytest

from fbb import ingest_odds as odds
from fbb import validate


def price(american, **extra):
    # ESPN sends every price in several formats; slim() keeps only 'american'
    return {"value": 1.91, "displayValue": "10/11", "alternateDisplayValue": american,
            "decimal": 1.91, "fraction": "10/11", "american": american, **extra}


TEAM_REF = "http://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/seasons/2024/teams/{}?lang=en"

# DraftKings item for 401585184 (2024 shape: team close/current, top-level open/close/current)
DK_2024 = {
    "$ref": "http://sports.core.api.espn.com/.../odds/40",
    "provider": {"$ref": "http://.../providers/40", "id": "40", "name": "DraftKings", "priority": 0},
    "details": "NO -4.5", "overUnder": 236.5, "spread": 4.5, "overOdds": -108.0, "underOdds": -112.0,
    "awayTeamOdds": {
        "favorite": True, "underdog": False, "moneyLine": -192, "spreadOdds": -110.0,
        # the favorite's pointSpread comes without value/decimal, only the american string
        "close": {"pointSpread": {"alternateDisplayValue": "-4.5", "american": "-4.5"},
                  "spread": price("-110"), "moneyLine": price("-192")},
        "current": {"pointSpread": {"alternateDisplayValue": "-4.5", "american": "-4.5"},
                    "spread": price("-110"), "moneyLine": price("-192")},
        "team": {"$ref": TEAM_REF.format(3)},
    },
    "homeTeamOdds": {
        "favorite": False, "underdog": True, "moneyLine": 160, "spreadOdds": -110.0,
        "close": {"pointSpread": price("+4.5"), "spread": price("-110"), "moneyLine": price("+160")},
        "current": {"pointSpread": price("+4.5"), "spread": price("-110"), "moneyLine": price("+160")},
        "team": {"$ref": TEAM_REF.format(6)},
    },
    "moneylineWinner": False, "spreadWinner": False,
    "open": {"over": price("-110"), "under": price("-110"), "total": price("235.5")},
    "close": {"over": price("-108"), "under": price("-112"), "total": price("236.5")},
    "current": {"over": price("-108"), "under": price("-112"), "total": price("236.5")},
    "links": [{"href": "https://sportsbook.draftkings.com/...", "rel": ["home"]}],
    "propBets": {"$ref": "http://.../propBets"},
}

RESPONSE = {"count": 3, "items": [
    {"provider": {"id": "200", "name": "DraftKings - Live Odds"}, "spread": -11.5, "overUnder": 250.5},
    {"provider": {"id": "38", "name": "Caesars Sportsbook (New Jersey)"}, "spread": 5.0, "overUnder": 237.0},
    DK_2024,
]}

# 2022 shape (game 401360137, LAC -7 at home): only `current` on the team sides, no open/close
DK_2022 = {
    "provider": {"id": "40", "name": "DraftKings"},
    "details": "LAC -7", "overUnder": 210.5, "spread": -7.0,
    "homeTeamOdds": {"favorite": True, "moneyLine": -300, "current": {"pointSpread": price("-7"),
                                                                       "moneyLine": price("-300")}},
    "awayTeamOdds": {"favorite": False, "moneyLine": 235, "current": {"pointSpread": price("+7"),
                                                                       "moneyLine": price("+235")}},
    "current": {"total": price("210.5")},
}


def test_pick_line_takes_the_seasons_book_by_exact_name_only():
    assert odds.pick_line(RESPONSE, 2024) is DK_2024
    live_only = {"items": [RESPONSE["items"][0], RESPONSE["items"][1]]}
    assert odds.pick_line(live_only, 2024) is None          # no fallback to another book or to live odds
    assert odds.pick_line({"count": 0, "items": []}, 2024) is None
    assert odds.pick_line(None, 2024) is None


def test_2024_25_takes_espn_bet_and_only_that_season():
    espn_bet = {"provider": {"id": "58", "name": "ESPN BET"}, "spread": -9.5, "overUnder": 231.5}
    espn_live = {"provider": {"id": "59", "name": "ESPN Bet - Live Odds"}, "spread": 3.0, "overUnder": 240.5}
    response = {"items": [espn_live, espn_bet, DK_2024]}
    assert odds.book_for(2025) == "ESPN BET"
    assert odds.pick_line(response, 2025) is espn_bet       # not DraftKings, not live odds
    for season in (2024, 2026, 2027):
        assert odds.book_for(season) == "DraftKings"
        assert odds.pick_line(response, season) is DK_2024
    assert odds.pick_line({"items": [espn_live, espn_bet]}, 2026) is None   # no ESPN BET fallback in other seasons


def test_slim_drops_links_and_duplicate_formats():
    s = odds.slim(DK_2024)
    text = repr(s)
    assert "$ref" not in text and "links" not in s and "propBets" not in s
    assert s["provider"] == {"id": "40", "name": "DraftKings", "priority": 0}
    assert s["homeTeamOdds"]["close"]["moneyLine"] == {"american": "+160"}
    assert s["close"]["total"] == {"american": "236.5"}
    assert s["homeTeamOdds"]["team"] == {"id": "6"} and s["awayTeamOdds"]["team"] == {"id": "3"}
    assert s["homeTeamOdds"]["moneyLine"] == 160 and s["spread"] == 4.5   # plain numbers untouched


@pytest.mark.parametrize("text, want", [
    ("-4.5", -4.5), ("+160", 160), ("235.5", 235.5), ("EVEN", 100), ("PK", 0),
    ("OFF", None), (None, None), (-110, -110),
])
def test_american(text, want):
    assert odds.american(text) == want


def test_sign_convention_top_level_spread_is_the_home_line():
    # 2024: DAL (home) +4.5 underdog, details names the away favorite
    s = odds.slim(DK_2024)
    assert s["spread"] > 0 and not s["homeTeamOdds"]["favorite"] and s["details"].startswith("NO ")
    # 2022: LAC (home) -7 favorite
    assert DK_2022["spread"] < 0 and DK_2022["homeTeamOdds"]["favorite"]
    for item in (s, DK_2022):
        ln = odds.lines(item)
        assert ln["home_spread_close"] == odds.american(item["spread"])
        assert ln["away_spread_close"] == -ln["home_spread_close"]


def test_lines_close_and_open():
    ln = odds.lines(odds.slim(DK_2024))
    assert ln["away_spread_close"] == -4.5 and ln["home_spread_close"] == 4.5
    assert ln["total_close"] == 236.5 and ln["total_open"] == 235.5
    assert ln["away_ml_close"] == -192 and ln["home_ml_close"] == 160
    assert ln["away_spread_open"] is None                  # 2024 kept no per-team open line


def test_lines_fall_back_to_current():
    ln = odds.lines(DK_2022)
    assert ln["home_spread_close"] == -7 and ln["away_spread_close"] == 7
    assert ln["total_close"] == 210.5 and ln["total_open"] is None
    assert ln["home_ml_close"] == -300 and ln["away_ml_close"] == 235


def test_lines_fall_back_to_the_top_level_spread():
    item = {"spread": -2.5, "overUnder": 220.0, "homeTeamOdds": {"moneyLine": -140}, "awayTeamOdds": {"moneyLine": 120}}
    ln = odds.lines(item)
    assert (ln["home_spread_close"], ln["away_spread_close"], ln["total_close"]) == (-2.5, 2.5, 220.0)
    assert (ln["home_ml_close"], ln["away_ml_close"]) == (-140, 120)


def test_vig_free_probability():
    p_no, p_dal = odds.vig_free_prob(-192, 160), odds.vig_free_prob(160, -192)
    assert p_no + p_dal == pytest.approx(1)
    raw_no, raw_dal = 192 / 292, 100 / 260                  # break-even probabilities, sum > 1 (the vig)
    assert raw_no + raw_dal > 1
    assert p_no == pytest.approx(raw_no / (raw_no + raw_dal))
    assert p_no == pytest.approx(0.6309, abs=1e-4)
    assert odds.vig_free_prob(-110, -110) == pytest.approx(0.5)
    assert odds.vig_free_prob(None, 120) is None


def test_implied_points():
    assert odds.implied_points(236.5, -4.5) == 120.5       # NO, the favorite
    assert odds.implied_points(236.5, 4.5) == 116.0        # DAL
    assert odds.implied_points(236.5, -4.5) + odds.implied_points(236.5, 4.5) == 236.5
    assert odds.implied_points(None, 3) is None


def test_validate_has_game_odds_checks():
    names = [c.name for c in validate.CHECKS if c.table in ("core.game_odds", "raw.espn_game_odds")]
    assert len(names) >= 3
    assert all(c.severity in ("error", "warn") for c in validate.CHECKS)
