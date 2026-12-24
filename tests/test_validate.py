"""fbb.validate's checks and the build SQL behind them (postponed games, stale loads), offline: the SQL text of the
checks and build scripts, and validate.run() on a fake connection."""
import re

import pytest

from fbb import config, validate

SCHEDULE = (config.SQL_BUILD_DIR / "10_core_team_schedule.sql").read_text(encoding="utf-8")
ODDS = (config.SQL_BUILD_DIR / "12_core_game_odds.sql").read_text(encoding="utf-8")

STALE_BOX = "latest season: the last NBA game day that's over has box scores for at least half its games"
STALE_DAYS = "latest season: loaded through the last fantasy day with NBA games that's over"
COMPLETE = "latest season: box scores (stats.nba.com, else the ESPN fallback) have every game ESPN scheduled, by date"
ET_TODAY = "(now() AT TIME ZONE 'America/New_York')::date"
NBA_TODAY = "((now() AT TIME ZONE 'America/New_York') - interval '6 hours')::date"   # yesterday until 6 AM Eastern


def check(name):
    return next(c for c in validate.CHECKS if c.name == name)


def flat(sql):
    return " ".join(sql.split())


def code(sql):
    """SQL without its -- comments."""
    return re.sub(r"--[^\n]*", "", sql)


def cte(sql, name):
    """The body of `name AS (...)`, by matching parentheses."""
    start = sql.index(f"{name} AS (") + len(f"{name} AS (")
    depth = 1
    for i, ch in enumerate(sql[start:], start):
        depth += {"(": 1, ")": -1}.get(ch, 0)
        if depth == 0:
            return sql[start:i]
    raise ValueError(f"unclosed CTE {name}")


# ---------------------------------------------------------------------------------------------- checks

def test_no_check_uses_the_servers_date():
    # current_date is UTC on Neon: from 7 PM Eastern it is already tomorrow
    assert [c.name for c in validate.CHECKS if "current_date" in c.sql] == []


@pytest.mark.parametrize("name", [STALE_BOX, STALE_DAYS])
def test_stale_load_checks_fail_the_refresh_in_season_only(name):
    c = check(name)
    sql = flat(c.sql)
    assert c.severity == "error" and not c.requires
    assert NBA_TODAY in sql                                       # late West Coast games aren't due before 6 AM
    assert re.search(r"max\(season\)( AS season)? FROM core\.seasons", sql)   # latest season only
    assert "t.game_date < n.d AND t.game_date >= n.d - 10" in sql  # days that are over, a game day in the last 10
    assert "ORDER BY t.game_date DESC LIMIT 1" in sql             # the last game day: days without games are skipped


def test_stale_box_scores_need_half_the_games_postponed_aside():
    sql = flat(check(STALE_BOX).sql)
    assert "NOT t.postponed" in sql
    assert "LEFT JOIN core.player_games p ON p.game_date = l.game_date" in sql   # no box score at all is a row
    assert "HAVING count(DISTINCT p.game_id) < 0.5 * l.games" in sql


def test_stale_player_days_stay_inside_the_fantasy_season():
    sql = flat(check(STALE_DAYS).sql)
    assert "t.scoring_period BETWEEN a.first_scoring_period AND a.final_scoring_period" in sql
    assert ("WHERE NOT EXISTS (SELECT 1 FROM core.player_days pd "
            "WHERE pd.season = l.season AND pd.scoring_period >= l.scoring_period)") in sql


def test_completeness_warning_counts_eastern_days_before_today_on_both_sides():
    c = check(COMPLETE)
    sql = flat(c.sql)
    assert c.severity == "warn"
    assert f"today AS (SELECT {ET_TODAY} AS d)" in sql
    assert sql.count("AND game_date < (SELECT d FROM today)") == 2   # a game that finishes and loads today isn't flagged
    assert "NOT postponed" in sql


@pytest.mark.parametrize("name", ["exactly one opening night (null prev_game_date) per team-season",
                                  "games per team-season between 80 and 85", COMPLETE,
                                  "at least 90% of played games each season have a line"])
def test_counts_of_games_leave_postponed_games_out(name):
    assert re.search(r"NOT (t\.)?postponed", check(name).sql)


def test_postponed_games_have_grain_and_known_answer_checks():
    names = {c.name: c for c in validate.CHECKS if c.table == "core.team_schedule"}
    assert "AND b.postponed = a.postponed" in names["the two sides of a game agree on teams, date and postponed"].sql
    rest = next(c for n, c in names.items() if n.startswith("rest skips postponed games"))
    known = next(c for n, c in names.items() if n.startswith("known answer: 401810499"))
    assert rest.severity == known.severity == "error"
    assert "(401810499, true), (401857824, false)" in known.sql


class FakeCursor:
    """Answers the stale box-score check with one bad row and every other check with none."""

    def __init__(self):
        self.rows = []

    def execute(self, sql, params=None):
        hit = flat(check(STALE_BOX).sql) in flat(sql)
        if sql.startswith("SELECT to_regclass"):
            self.rows = [("exists",)]
        elif sql.startswith("SELECT count(*) FROM ("):
            self.rows = [(1 if hit else 0,)]
        else:
            self.rows = [("2026-12-21", 7, 0)] if hit else []

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_a_stale_load_fails_the_run(monkeypatch, capsys):
    class Conn(FakeCursor):
        def cursor(self):
            return FakeCursor()
    monkeypatch.setattr(validate, "get_conn", lambda: Conn())
    assert validate.run("core.player_games") is False           # fbb.refresh exits 1, the site says so
    out = capsys.readouterr().out
    assert f"FAIL  {STALE_BOX}  (1 rows)" in out and "('2026-12-21', 7, 0)" in out
    assert out.count("FAIL") == 1


# ---------------------------------------------------------------------------------------------- build SQL

def test_postponed_needs_a_finished_day_no_official_stats_and_no_box_score_for_either_team():
    sql = flat(code(SCHEDULE))
    assert (f"s.game_date < {NBA_TODAY} AND s.stats_official IS NOT TRUE "
            "AND b.team IS NULL AND bo.team IS NULL AS postponed") in sql
    assert "(g ->> 'statsOfficial')::boolean AS stats_official" in sql
    assert "boxed AS ( SELECT DISTINCT game_date, team FROM core.player_games )" in sql
    assert "LEFT JOIN boxed b ON b.game_date = s.game_date AND b.team = core.nba_team_abbrev(tm.abbrev)" in sql
    assert "LEFT JOIN boxed bo ON bo.game_date = s.game_date AND bo.team = core.nba_team_abbrev(opp.abbrev)" in sql


def test_rest_columns_skip_postponed_games():
    sql = code(SCHEDULE)
    rest = cte(sql, "rest")
    assert rest.count("lag(") == 2 and "WHERE NOT postponed" in rest
    assert sql.count("lag(") == 2                                 # no lag() outside the CTE that leaves them out
    assert "LEFT JOIN rest r USING (espn_game_id, pro_team_id)" in flat(sql)


def test_the_schedule_builds_after_the_box_scores_it_reads():
    names = sorted(p.name for p in config.SQL_BUILD_DIR.glob("[0-9][0-9]_*.sql"))   # fbb.refresh.build's order
    assert (names.index("09_core_player_games.sql") < names.index("10_core_team_schedule.sql")
            < names.index("12_core_game_odds.sql"))


def test_odds_scores_match_the_scheduled_date_only():
    sql = flat(code(ODDS))
    assert "AND s.game_date = i.game_date" in sql
    assert "BETWEEN i.game_date" not in sql and "abs(s.game_date - i.game_date)" not in sql
