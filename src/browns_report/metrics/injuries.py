"""One injury read-out per player, from three publications of the same report.

The sources do not say the same thing, and they are not equally good:

1. **The club site** carries the practice report day by day for this game --
   the only free source that does -- so it wins when it covers this matchup.
2. **The nflverse weekly file** is the same official report, but only its last
   practice day. It fills in when a club site has not published yet.
3. **ESPN** is news rather than the report: fastest, carries IR and return
   dates, and covers players the official report never lists.

Rows are merged on the player, with the better source winning each field and
every row keeping the source it came from. The practice progression (DNP to
limited to full, or the other way) is kept as published.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import pandas as pd

from browns_report.metrics.units_map import unit_for_position
from browns_report.teams import abbr_for

OUT_STATUSES = ("Out", "Injured Reserve", "Doubtful")


@dataclass
class PlayerInjury:
    team: str
    player: str
    position: str | None = None
    unit: str | None = None
    gsis_id: str | None = None
    espn_id: str | None = None
    status: str | None = None          # Out, Doubtful, Questionable, ...
    injury: str | None = None
    practice: list[tuple[str, str | None]] = field(default_factory=list)
    practice_final: str | None = None  # DNP, LP, FP
    return_date: str | None = None
    source: str = ""
    note: str | None = None

    @property
    def unavailable(self) -> bool:
        return (self.status or "") in OUT_STATUSES


_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def match_key(name: str) -> str:
    """A name reduced to what the sources agree on.

    They do not spell a player the same way: the club site writes "A.J.
    Player", ESPN "AJ Player", a roster "A.J. Player Jr." So punctuation,
    spacing, case and generational suffixes all come out, and what is left is
    letters and digits.

    A source can also name nobody: a depth-chart row carrying an id and a NaN
    where the name goes passed `name or ""`, because NaN is truthy, and then
    raised on `.replace`. A nameless player has no key.
    """
    if not isinstance(name, str):
        return ""
    words = [w for w in name.replace(".", " ").replace("'", "").split()]
    kept = [w for w in words if w.strip(".").lower() not in _SUFFIXES]
    return "".join(ch for ch in "".join(kept) if ch.isalnum()).lower()


_key = match_key


def from_club_site(reports: Iterable[dict] | None) -> list[PlayerInjury]:
    rows: list[PlayerInjury] = []
    for report in reports or []:
        team = report.get("club")
        for row in report.get("rows", []):
            practice = [(day, code) for day, code in row.get("practice", [])]
            final = next((code for _, code in reversed(practice) if code), None)
            rows.append(PlayerInjury(
                team=team, player=row.get("player"), position=row.get("position"),
                unit=unit_for_position(row.get("position")),
                status=row.get("game_status"), injury=row.get("injury"),
                practice=practice, practice_final=final, source="club site"))
    return rows


def from_weekly_file(weekly: pd.DataFrame | None) -> list[PlayerInjury]:
    if weekly is None or weekly.empty:
        return []
    from browns_report.sources.injury_reports import normalize_practice

    def said(row, column: str) -> str | None:
        """A published field, or None where the column is empty. Every column
        here is optional in practice: a player can be given a game status with
        no practice participation listed, or the other way round, and the gap
        arrives as NaN, which is truthy."""
        value = getattr(row, column, None)
        return value.strip() or None if isinstance(value, str) else None

    rows = []
    for row in weekly.itertuples():
        final = normalize_practice(getattr(row, "practice_status", None))
        rows.append(PlayerInjury(
            team=said(row, "team"), player=said(row, "full_name"),
            position=said(row, "position"),
            unit=unit_for_position(said(row, "position")),
            gsis_id=said(row, "gsis_id"),
            status=said(row, "report_status"),
            injury=said(row, "report_primary_injury"),
            practice=[("Final", final)] if final else [], practice_final=final,
            source="weekly file"))
    return rows


def from_nfl_com(rows: Iterable[dict] | None) -> list[PlayerInjury]:
    """NFL.com's league-wide page: the same official report, latest day only."""
    out = []
    for row in rows or []:
        code = row.get("practice")
        out.append(PlayerInjury(
            team=row.get("club"), player=row.get("player"), position=row.get("position"),
            unit=unit_for_position(row.get("position")),
            status=row.get("game_status"), injury=row.get("injury"),
            practice=[("Latest", code)] if code else [], practice_final=code,
            source="NFL.com"))
    return out


def from_espn(rows: Iterable[dict] | None) -> list[PlayerInjury]:
    out = []
    for row in rows or []:
        status = row.get("status")
        if status in (None, "Active"):
            continue
        out.append(PlayerInjury(
            team=row.get("club") or abbr_for(row.get("espn_team") or "") or None,
            player=row.get("player"), position=row.get("position"),
            unit=unit_for_position(row.get("position")),
            espn_id=row.get("espn_id"), status=status,
            injury=row.get("body_part"), return_date=row.get("return_date"),
            source="ESPN"))
    return out


def merge(*sources: list[PlayerInjury]) -> list[PlayerInjury]:
    """Merge read-outs, earlier sources winning each field they carry."""
    merged: dict[tuple[str, str], PlayerInjury] = {}
    for rows in sources:
        for row in rows:
            if not row.player:
                continue
            key = (row.team or "", _key(row.player))
            existing = merged.get(key)
            if existing is None:
                merged[key] = row
                continue
            for name in ("position", "unit", "gsis_id", "espn_id", "status", "injury",
                         "practice_final", "return_date", "note"):
                if getattr(existing, name) in (None, "", []) and getattr(row, name) not in (None, ""):
                    setattr(existing, name, getattr(row, name))
            if not existing.practice and row.practice:
                existing.practice = row.practice
            if row.source not in existing.source:
                existing.source = f"{existing.source} + {row.source}"
    return sorted(merged.values(), key=lambda r: (r.team or "", r.player or ""))


def for_team(rows: Iterable[PlayerInjury], team: str) -> list[PlayerInjury]:
    return [row for row in rows if row.team == team]


def to_frame(rows: Iterable[PlayerInjury]) -> pd.DataFrame:
    return pd.DataFrame([{
        "team": r.team, "player": r.player, "position": r.position, "unit": r.unit,
        "gsis_id": r.gsis_id, "status": r.status, "injury": r.injury,
        "practice_final": r.practice_final, "return_date": r.return_date,
        "source": r.source,
    } for r in rows])
