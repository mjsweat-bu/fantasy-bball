"""Owner labels: the dashboard names every team after its owner, "First L.", and never shows the ESPN team
name, its abbreviation or ESPN display names (handles like "ESPNFAN0123456789").

    from fbb.owners import anonymize_teams
    teams = anonymize_teams(read_query("league_teams.sql"))   # team_name / abbrev / display_name replaced

Labels come from core.members.full_name and are worked out over every member in the frame at once, so the same
person gets the same label on every page and in every season. Pure (DataFrames in, DataFrames out): tested
offline in tests/test_owners.py.
"""
from __future__ import annotations

from collections import defaultdict

import pandas as pd


SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def _parts(full) -> list[str]:
    """Words of a full name, without a trailing suffix ("Jr.", "III"), so the last name is the surname."""
    parts = full.split() if isinstance(full, str) else []
    while len(parts) > 2 and parts[-1].lower().rstrip(".,") in SUFFIXES:
        parts.pop()
    return parts


def _label(parts: list[str], n: int) -> str | None:
    """'First L.' with n letters of the last name (no dot once the whole last name shows)."""
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    last = parts[-1]
    return f"{parts[0]} {last[:n]}" + ("." if n < len(last) else "")


def _initials(parts: list[str], n: int) -> str | None:
    """'FL': first initial plus n letters of the last name, upper case."""
    if not parts:
        return None
    return (parts[0][0] + (parts[-1][:n] if len(parts) > 1 else "")).upper()


def _distinct(names: dict, render, sep=" ") -> dict:
    """{key: full name} -> {key: render(parts, n)}, where n (letters of the last name) grows for the people who
    would otherwise share a result until they don't. People still sharing one (same last name, so more letters
    can't help) are numbered in the order given: the first keeps it, the next get sep + '2', sep + '3'.
    A blank name -> None."""
    parts = {k: _parts(v) for k, v in names.items()}
    n = dict.fromkeys(parts, 1)
    while True:
        out = {k: render(p, n[k]) for k, p in parts.items()}
        groups = defaultdict(list)
        for k, v in out.items():
            if v is not None:
                groups[v].append(k)
        clashes = [g for g in groups.values() if len(g) > 1]
        grew = False
        for g in clashes:
            for k in g:
                # more letters only help against a different last name; the rest get numbered instead
                differs = any(parts[j][-1:] != parts[k][-1:] for j in g)
                if differs and len(parts[k]) > 1 and n[k] < len(parts[k][-1]):
                    n[k] += 1
                    grew = True
        if not grew:
            break
    for g in clashes:
        for i, k in enumerate(g[1:], start=2):                  # in the order given
            out[k] = f"{out[k]}{sep}{i}"
    return out


def member_labels(full_names: dict) -> dict:
    """{member_id: full name} -> {member_id: 'First L.'}, distinct across everyone given."""
    return _distinct(full_names, _label)


def member_initials(full_names: dict) -> dict:
    """{member_id: full name} -> {member_id: 'FL'}, distinct across everyone given (the abbrev stand-in)."""
    return _distinct(full_names, _initials, sep="")


def anonymize_teams(teams: pd.DataFrame) -> pd.DataFrame:
    """league_teams.sql rows (one per team per owner, with member_id, is_primary, full_name) -> the same rows with
    team_name = the primary owner's label (else the first owner listed; no owner: 'Team <id>'), abbrev = that
    owner's initials (no owner: None) and display_name = each row's own owner label. full_name is dropped."""
    t = teams.copy()
    # primary owners first (latest season first), so when a name has to be numbered a team's lead owner keeps it
    owned = t[t.member_id.notna()].assign(_p=lambda d: d.is_primary.fillna(False).astype(bool))
    members = owned.sort_values(["_p", "season"], ascending=False, kind="stable").drop_duplicates("member_id")
    full = dict(zip(members.member_id, members.full_name))
    label, initials = member_labels(full), member_initials(full)

    lead = {}
    for (season, team_id), g in t.groupby(["season", "team_id"], sort=False):
        owned = g[g.member_id.notna()]
        prim = owned[owned.is_primary.fillna(False).astype(bool)]
        pick = prim if len(prim) else owned
        lead[(season, team_id)] = pick.member_id.iloc[0] if len(pick) else None

    keys = list(zip(t.season, t.team_id))
    lead_of = [lead[k] for k in keys]
    t["team_name"] = [label.get(m) or f"Team {tid}" for m, (_, tid) in zip(lead_of, keys)]
    t["abbrev"] = [initials.get(m) for m in lead_of]
    t["display_name"] = [label.get(m) if m == m and m is not None else None for m in t.member_id]
    return t.drop(columns=["full_name"], errors="ignore")
