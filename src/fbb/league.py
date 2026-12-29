"""League rules and defaults shared by the lineup tools, the trade tools and the dashboard API.

One copy, so analysis/lineup.py (the dashboard's start/sit) and analysis/daily_lineup.py (the week
plan and waivers) can't drift apart on how likely a tagged player is to play.
"""

TEAM_ID = 4          # the owner's ESPN team: the default for --team and the dashboard

# starting lineup: one of each position and two utility slots (bench and IR don't score)
SLOTS = ["PG", "SG", "SF", "PF", "C", "UT", "UT"]

# the nine categories, in display order (dashboard/web/src/types.ts CATS matches this)
CATS = ["PTS", "REB", "AST", "3PM", "STL", "BLK", "TO", "FG%", "FT%"]

# chance a player plays a game his team plays, by ESPN injury tag. Hand-set. Without model projections it
# is the chance on every day. With them, fbb.ml.projections.combine_p_play maps the model's P(plays) by
# tag, fit on the tag history (fbb.ml.tag_calibration): ACTIVE / NORMAL are calibrated (higher for a game
# today), OUT is 0 today and small later, the other non-zero tags (DAY_TO_DAY ...) cap the model's P at
# the value here, and tags worth 0 here other than OUT stay 0. Not the ML v0 baseline (see
# src/fbb/ml/baseline.py). IR-slot players don't play.
PLAY_PROB = {"ACTIVE": 1.0, "NORMAL": 1.0, "PROBABLE": 0.9, "DAY_TO_DAY": 0.65,
             "QUESTIONABLE": 0.5, "DOUBTFUL": 0.2, "OUT": 0.0, "INJURY_RESERVE": 0.0,
             "SUSPENSION": 0.0}

# the tags ESPN allows in an IR slot. A player there who has lost his tag blocks every add until he's moved off it
IR_TAGS = {"OUT", "INJURY_RESERVE"}


def roster_room(spots, active, ir_slots, on_ir, healthy=0):
    """(open roster spots, IR slots open for a player who is out): how many players a team can add without a drop. spots and
    active: roster spots without the IR slots, and the players in them; healthy: how many of the on_ir have lost their tag. Each
    of those needs a roster spot before ESPN allows an add; if there isn't one, somebody who is out has to go to IR for him first."""
    spare = spots - active - healthy
    return max(spare, 0), max(ir_slots - on_ir + healthy + min(spare, 0), 0)


def play_prob(status: str | None) -> float:
    """PLAY_PROB for an ESPN injury tag; no tag means healthy, and a tag not in the table counts as healthy."""
    return PLAY_PROB.get(status or "ACTIVE", 1.0)
