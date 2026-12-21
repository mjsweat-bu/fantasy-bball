"""fbb.owners: the dashboard shows owners ("First L."), never ESPN team names. Offline, made-up names."""
import json

import pandas as pd

from fbb.owners import anonymize_teams, member_initials, member_labels

COLS = ["season", "team_id", "team_name", "abbrev", "member_id", "is_primary", "display_name", "full_name"]


def test_first_name_and_last_initial():
    assert member_labels({"a": "Ann Lee", "b": "Bo Knight", "c": "Cy Ross-Vale"}) == {
        "a": "Ann L.", "b": "Bo K.", "c": "Cy R."}
    assert member_initials({"a": "Ann Lee", "b": "Bo Knight"}) == {"a": "AL", "b": "BK"}


def test_same_first_name_different_initial_stays_short():
    assert member_labels({"a": "Ann Lee", "b": "Ann Moe"}) == {"a": "Ann L.", "b": "Ann M."}


def test_clashing_labels_grow_the_last_name_until_they_differ():
    assert member_labels({"a": "Cal Pyke", "b": "Cal Pruitt", "c": "Dee Park"}) == {
        "a": "Cal Py.", "b": "Cal Pr.", "c": "Dee P."}
    assert member_initials({"a": "Jo Sand", "b": "Jay Sole"}) == {"a": "JSA", "b": "JSO"}
    # same last name: more letters can't help, so number them (labels already differ by first name)
    assert member_initials({"a": "Nina Gray", "b": "Ned Gray"}) == {"a": "NG", "b": "NG2"}
    assert member_labels({"a": "Nina Gray", "b": "Ned Gray"}) == {"a": "Nina G.", "b": "Ned G."}


def test_suffixes_are_skipped():
    assert member_labels({"a": "Tom Reed Jr.", "b": "Lou Vance III"}) == {"a": "Tom R.", "b": "Lou V."}
    assert member_initials({"a": "Tom Reed Jr."}) == {"a": "TR"}


def test_whole_last_name_drops_the_dot():
    assert member_labels({"a": "Al Li", "b": "Al Lin"}) == {"a": "Al Li", "b": "Al Li."}


def test_identical_names_are_numbered_and_blank_names_are_none():
    out = member_labels({"a": "Sam Hill", "b": "Sam Hill", "c": "Prince", "d": None, "e": "  "})
    assert (out["a"], out["b"], out["c"], out["d"], out["e"]) == ("Sam H.", "Sam H. 2", "Prince", None, None)


def frame():
    t = [
        (2025, 1, "Hoop Dreams", "HD", "{A}", True, "ESPNFAN123", "Ann Lee"),
        (2025, 2, "Net Gains", "NG", "{B}", True, "bigbo99", "Bo Knight"),
        (2026, 1, "Net Gains II", "NG2", "{B}", True, "bigbo99", "Bo Knight"),
        (2026, 1, "Net Gains II", "NG2", "{E}", False, "evee", "Eve Stone"),
        (2026, 2, "Hoop Dreams", "HD", "{A}", True, "ESPNFAN123", "Ann Lee"),
        (2026, 3, "Ghost Town", "GT", None, None, None, None),
    ]
    return pd.DataFrame(t, columns=COLS)


def test_anonymize_teams_uses_the_primary_owner_everywhere():
    out = anonymize_teams(frame())
    assert "full_name" not in out
    by = out.set_index(["season", "team_id", "member_id"])
    assert by.loc[(2026, 1, "{B}"), ["team_name", "abbrev", "display_name"]].tolist() == ["Bo K.", "BK", "Bo K."]
    assert by.loc[(2026, 1, "{E}"), ["team_name", "display_name"]].tolist() == ["Bo K.", "Eve S."]   # co-owner
    ghost = out[out.team_id.eq(3)].iloc[0]
    assert ghost.team_name == "Team 3" and pd.isna(ghost.abbrev) and pd.isna(ghost.display_name)


def test_a_numbered_clash_leaves_the_team_lead_unnumbered():
    t = frame()
    t.loc[t.member_id.eq("{E}"), ["member_id", "full_name"]] = ["{0}", "Bob Knight"]   # sorts before {B}
    t.loc[t.member_id.eq("{B}"), "full_name"] = "Bo Knight"
    out = anonymize_teams(t).set_index(["season", "team_id", "member_id"])
    assert out.loc[(2026, 1, "{B}"), "abbrev"] == "BK"                  # the primary keeps the plain initials


def test_anonymize_teams_leaves_no_team_name_abbrev_or_handle():
    text = json.dumps(anonymize_teams(frame()).astype(object).where(lambda d: d.notna(), None).to_dict("records"))
    for real in ("Hoop Dreams", "Net Gains", "Ghost Town", "HD", "NG", "GT", "ESPNFAN123", "bigbo99", "evee"):
        assert real not in text, real


def test_anonymize_teams_without_a_primary_takes_the_first_owner():
    t = frame()
    t.loc[t.season.eq(2026) & t.team_id.eq(1), "is_primary"] = False
    out = anonymize_teams(t)
    assert set(out[(out.season == 2026) & (out.team_id == 1)].team_name) == {"Bo K."}
