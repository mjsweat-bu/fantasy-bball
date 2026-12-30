"""fbb.league: one copy of the league rules the lineup tools and the dashboard share."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from fbb import league  # noqa: E402


def test_play_prob_defaults():
    assert league.play_prob("ACTIVE") == league.play_prob(None) == 1.0
    assert league.play_prob("DAY_TO_DAY") == 0.65
    assert league.play_prob("OUT") == league.play_prob("SUSPENSION") == league.play_prob("INJURY_RESERVE") == 0.0
    assert league.play_prob("SOME_NEW_TAG") == 1.0
    assert all(0.0 <= p <= 1.0 for p in league.PLAY_PROB.values())


def test_lineup_tools_share_one_table():
    import daily_lineup as dl
    import lineup
    import trade_eval as te
    import league_state as ls
    assert not hasattr(lineup, "P_PLAY")
    assert lineup.PLAY_PROB is dl.PLAY_PROB is league.PLAY_PROB
    assert lineup.play_prob is dl.play_prob is league.play_prob
    assert lineup.SLOTS is te.SLOTS is league.SLOTS
    assert ls.CATS is league.CATS


def test_daily_lineup_player_uses_shared_play_prob():
    import daily_lineup as dl
    p = dl.Player(id=1, name="A", pro_team=1, slots=[0], line={}, status="DAY_TO_DAY", slot=0)
    assert p.play_prob == league.PLAY_PROB["DAY_TO_DAY"]
    p.slot = dl.IR
    assert p.play_prob == 0.0


def test_cats_match_the_front_end():
    ts = (ROOT / "dashboard" / "web" / "src" / "types.ts").read_text(encoding="utf-8")
    assert 'export const CATS: Cat[] = ["' + '", "'.join(league.CATS) + '"];' in ts


def test_roster_room():
    room = lambda active, on_ir, healthy=0: league.roster_room(16, active, 2, on_ir, healthy)   # noqa: E731
    assert room(16, 2) == (0, 0) and room(15, 1) == (1, 1) and room(16, 0) == (0, 2)
    # a player on IR who is healthy again takes a roster spot first, and leaves his IR slot to somebody who is out
    assert room(15, 2, 1) == (0, 1) and room(14, 1, 1) == (1, 2)
    # without a spot for him, somebody who is out has to use that IR slot to make way: no room for an add
    assert room(16, 2, 1) == (0, 0) and room(16, 1, 1) == (0, 1) and room(18, 0) == (0, 0)
