"""The official injury report, read from the two places that publish it.

**Club sites** (`www.clevelandbrowns.com/team/injury-report/` and the other
clubs' equivalents) show the practice report *day by day* -- one column per
practice day plus game status -- for both clubs in the week's matchup. This is
the only free source with the Wednesday-to-Friday progression; nflverse and
NFL.com both keep only the latest day. The Browns' own page is therefore the
primary source for both teams in a Browns game.

**NFL.com** (`/injuries/`) shows every game of the week, grouped by game day,
with only the latest practice status. It is the league-wide cross-check and
the fallback when a club site fails.

Things measured on 2026-09-14 that the parsers depend on:

* The practice-day columns follow the game day. A Sunday game reads Wed/Thu/
  Fri, a Monday game Thu/Fri/Sat, a Wednesday opener Sun/Mon/Tue. Columns are
  read from the header, never assumed.
* "(-)" means not listed. A blank cell also means not listed that day (a
  veteran rest day added mid-week shows as blank on the earlier days).
* Game status arrives upper-case on club sites ("QUESTIONABLE") and title case
  on NFL.com, and includes "UNSPECIFIED" for rest designations.

Parsers return rows and do no arithmetic. Raw cell text is kept beside every
normalized value so a row can always be checked against the page.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from bs4 import BeautifulSoup

from browns_report.config import NFL_INJURIES_URL
from browns_report.sources.http import Archiver, FetchResult, fetch
from browns_report.teams import BY_ABBR, abbr_for

SOURCE_CLUB = "club_site"
SOURCE_NFL = "nfl_com"

PRACTICE_CODES = ("DNP", "LP", "FP")
_NFL_PRACTICE_TEXT = {
    "did not participate in practice": "DNP",
    "limited participation in practice": "LP",
    "full participation in practice": "FP",
}
GAME_STATUSES = ("Out", "Doubtful", "Questionable")
_NOT_LISTED = {"", "(-)", "-"}


def as_published(value: Any) -> str:
    """The text a source published, or "" where it published nothing.

    A parquet column with a gap carries NaN, not None or "", and NaN is truthy:
    on 2026-09-20 one row in the league (a cornerback given a Sunday
    designation with no practice participation listed) reached `.strip()` as a
    float and stopped the closing build.
    """
    return value if isinstance(value, str) else ""


def normalize_practice(text: Any) -> str | None:
    """"LP" -> "LP"; "Limited Participation in Practice" -> "LP"; "(-)" -> None."""
    clean = as_published(text).strip()
    if clean in _NOT_LISTED:
        return None
    if clean.upper() in PRACTICE_CODES:
        return clean.upper()
    return _NFL_PRACTICE_TEXT.get(clean.lower())


def normalize_game_status(text: Any) -> str | None:
    """"QUESTIONABLE" -> "Questionable"; "(-)" and blanks -> None.

    Anything else official but outside the three designations (e.g.
    "UNSPECIFIED" for a rest day) is kept, title-cased, rather than dropped.
    """
    clean = as_published(text).strip()
    if clean in _NOT_LISTED:
        return None
    return clean.title()


# ---------------------------------------------------------------------------
# Club sites
# ---------------------------------------------------------------------------


@dataclass
class ClubReport:
    club: str | None          # nflverse abbreviation
    club_label: str           # as printed
    practice_days: list[str]  # column labels, e.g. ["Wed", "Thu", "Fri"]
    rows: list[dict[str, Any]] = field(default_factory=list)


def club_site_url(abbr: str) -> str:
    return f"https://{BY_ABBR[abbr].site}/team/injury-report/"


def fetch_club_site(archiver: Archiver, abbr: str) -> FetchResult:
    return fetch(club_site_url(abbr), source=SOURCE_CLUB, archiver=archiver)


def parse_club_site(html: str) -> list[ClubReport]:
    """One ClubReport per table on a club site's injury page.

    Each row carries `practice` as a list of (day label, code or None) in
    column order, so the progression reads left to right.
    """
    soup = BeautifulSoup(html, "html.parser")
    reports: list[ClubReport] = []
    for container in soup.select(".nfl-o-injury-report__container"):
        name_el = container.select_one(".nfl-o-injury-report__club-name")
        table = container.find("table")
        if name_el is None or table is None:
            continue
        label = name_el.get_text(" ", strip=True)
        headers = [th.get_text(" ", strip=True) for th in table.select("thead th")]
        try:
            first_day = headers.index("Injury") + 1
            status_col = headers.index("Game Status")
        except ValueError:
            continue  # a table we do not recognize is skipped, never guessed at
        days = headers[first_day:status_col]

        report = ClubReport(club=abbr_for(label), club_label=label,
                            practice_days=days)
        for tr in table.select("tbody tr"):
            cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
            if len(cells) != len(headers):
                continue
            raw_days = cells[first_day:status_col]
            report.rows.append({
                "player": cells[0],
                "position": cells[1],
                "injury": cells[2] or None,
                "practice": [(day, normalize_practice(raw))
                             for day, raw in zip(days, raw_days)],
                "practice_raw": raw_days,
                "game_status": normalize_game_status(cells[status_col]),
                "game_status_raw": cells[status_col],
            })
        reports.append(report)
    return reports


def club_site_week(html: str) -> str | None:
    """The report week the page is showing ("WEEK 1"), when it says so."""
    soup = BeautifulSoup(html, "html.parser")
    selected = soup.select_one("select.d3-o-dropdown option[selected]")
    return selected.get_text(strip=True) if selected else None


# ---------------------------------------------------------------------------
# NFL.com league page
# ---------------------------------------------------------------------------


def fetch_nfl_com(archiver: Archiver) -> FetchResult:
    return fetch(NFL_INJURIES_URL, source=SOURCE_NFL, archiver=archiver)


def nfl_com_week(html: str) -> int | None:
    """The week in the page heading, "Injuries - WEEK 1" -> 1."""
    match = re.search(r"Injuries\s*-\s*WEEK\s+(\d+)", html, re.IGNORECASE)
    return int(match.group(1)) if match else None


def parse_nfl_com(html: str) -> list[dict[str, Any]]:
    """One row per player listed on NFL.com, with its game context.

    The page is a run of game-day headings, each followed by one section per
    game. A section holds the matchup strip (both clubs' abbreviations, as
    printed) and one table per club, titled by nickname.
    """
    soup = BeautifulSoup(html, "html.parser")
    wrap = soup.select_one(".nfl-o-injury-report__wrap")
    if wrap is None:
        return []

    rows: list[dict[str, Any]] = []
    game_day: str | None = None
    for el in wrap.find_all(["h2", "section"]):
        classes = el.get("class") or []
        if el.name == "h2" and "d3-o-section-title" in classes:
            game_day = el.get_text(" ", strip=True)
            continue
        if el.name != "section" or "nfl-o-injury-report__unit" not in classes:
            continue

        matchup = [abbr_for(a.get_text(strip=True)) for a in
                   el.select(".nfl-c-matchup-strip__team-abbreviation")]
        kickoff = " ".join(
            s.get_text(strip=True) for s in el.select(
                ".nfl-c-matchup-strip__date-time, .nfl-c-matchup-strip__date-timezone"))

        for title in el.select(".nfl-t-stats__title"):
            label = title.get_text(" ", strip=True)
            table = title.find_next("table")
            if table is None:
                continue
            headers = [th.get_text(" ", strip=True) for th in table.select("thead th")]
            for tr in table.select("tbody tr"):
                cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
                if len(cells) != len(headers) or len(cells) < 5:
                    continue
                rows.append({
                    "game_day": game_day,
                    "kickoff": kickoff or None,
                    "matchup": matchup,
                    "club": abbr_for(label),
                    "club_label": label,
                    "player": cells[0],
                    "position": cells[1],
                    "injury": cells[2] or None,
                    "practice": normalize_practice(cells[3]),
                    "practice_raw": cells[3],
                    "game_status": normalize_game_status(cells[4]),
                    "game_status_raw": cells[4],
                })
    return rows
