"""Clients for ESPN's two public NFL APIs.

* The core API (sports.core.api.espn.com) serves the live depth chart, team
  injuries, events and athletes. It is heavily normalized: lists are pages of
  `$ref` links, each of which is its own request.
* The site API serves one-request game summaries: injuries by team, odds,
  ESPN's FPI predictor, venue and box score. Use the site.web host --
  site.api.espn.com answers 403 to the same paths.

This module fetches and flattens payloads into plain rows. It does no
arithmetic.
"""

from __future__ import annotations

from typing import Any

from browns_report.config import ESPN_CORE_BASE, ESPN_SITE_BASE
from browns_report.sources.http import Archiver, FetchResult, fetch

SOURCE_CORE = "espn_core"
SOURCE_SITE = "espn_site"

# Core list endpoints page at 25 by default. 100 covers a team's full injury
# history for a season in one page; the depth chart is always one page.
CORE_PAGE_SIZE = 100


def _https(ref: str) -> str:
    # $ref links come back as http:// and redirect; ask for https directly.
    return "https://" + ref.split("://", 1)[1] if ref.startswith("http://") else ref


def _core(path: str, archiver: Archiver, params: dict[str, Any] | None = None) -> FetchResult:
    return fetch(f"{ESPN_CORE_BASE}{path}", source=SOURCE_CORE,
                 archiver=archiver, params=params)


def follow(archiver: Archiver, ref: str) -> FetchResult:
    """Resolve one `$ref` link from a core payload."""
    return fetch(_https(ref), source=SOURCE_CORE, archiver=archiver)


# ---------------------------------------------------------------------------
# Depth chart
# ---------------------------------------------------------------------------


def depth_chart(archiver: Archiver, *, season: int, team_id: int) -> FetchResult:
    return _core(f"/seasons/{season}/teams/{team_id}/depthcharts", archiver)


def athlete_id_from_ref(ref: str) -> str:
    """`.../athletes/4241463?lang=en` -> "4241463"."""
    return ref.split("/athletes/", 1)[1].split("?", 1)[0].split("/", 1)[0]


def parse_depth_chart(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten a depth chart into one row per formation, slot and player.

    Rows are ordered by formation as served, then slot as served, then rank.
    The athletes list inside a slot is *not* in rank order (a WR slot came
    back ranked 1, 4, 2 on 2026-09-14), so rank is read, never inferred from
    position in the list.
    """
    rows: list[dict[str, Any]] = []
    for formation in payload.get("items", []):
        for slot_key, slot in formation.get("positions", {}).items():
            position = slot.get("position", {})
            athletes = sorted(slot.get("athletes", []),
                              key=lambda a: a.get("rank", 99))
            for athlete in athletes:
                rows.append({
                    "formation": formation.get("name"),
                    "slot": slot_key,
                    "slot_name": position.get("displayName") or position.get("name"),
                    "slot_abbr": position.get("abbreviation"),
                    "rank": athlete.get("rank"),
                    "espn_id": athlete_id_from_ref(athlete["athlete"]["$ref"]),
                })
    return rows


# ---------------------------------------------------------------------------
# Injuries
# ---------------------------------------------------------------------------


def team_injuries(archiver: Archiver, *, team_id: int) -> FetchResult:
    """A page of `$ref` links, newest first, one per injury note."""
    return _core(f"/teams/{team_id}/injuries", archiver,
                 params={"limit": CORE_PAGE_SIZE})


def parse_injury(payload: dict[str, Any]) -> dict[str, Any]:
    """One injury note as a flat row.

    `status` is ESPN's label ("Out", "Questionable", "Injured Reserve",
    "Active"); `type.name` is the stable code (INJURY_STATUS_OUT, ...). Body
    part, side and return date live under `details` and are absent on
    "Active" notes, which are news items rather than injuries.
    """
    details = payload.get("details") or {}
    return {
        "injury_id": payload.get("id"),
        "espn_id": athlete_id_from_ref(payload["athlete"]["$ref"]),
        "date": payload.get("date"),
        "status": payload.get("status"),
        "status_code": (payload.get("type") or {}).get("name"),
        "body_part": details.get("type"),
        "location": details.get("location"),
        "side": details.get("side"),
        "detail": details.get("detail"),
        "return_date": details.get("returnDate"),
        "fantasy_status": (details.get("fantasyStatus") or {}).get("abbreviation"),
        "short_comment": payload.get("shortComment"),
    }


# ---------------------------------------------------------------------------
# Events and summaries
# ---------------------------------------------------------------------------


def team_events(archiver: Archiver, *, season: int, team_id: int) -> FetchResult:
    return _core(f"/seasons/{season}/teams/{team_id}/events", archiver,
                 params={"limit": CORE_PAGE_SIZE})


def athlete(archiver: Archiver, *, season: int, espn_id: str) -> FetchResult:
    return _core(f"/seasons/{season}/athletes/{espn_id}", archiver)


def _float(value: Any) -> float | None:
    try:
        return None if value is None or value == "" else float(value)
    except (TypeError, ValueError):
        return None


def parse_summary_injuries(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Injury notes from a game summary, one row per player, with club.

    Team abbreviations are ESPN's (WSH, LAR); callers map them through
    `teams.abbr_for`.
    """
    rows = []
    for block in summary.get("injuries", []):
        team = (block.get("team") or {}).get("abbreviation")
        for item in block.get("injuries", []):
            athlete = item.get("athlete") or {}
            details = item.get("details") or {}
            rows.append({
                "espn_team": team,
                "espn_id": athlete.get("id"),
                "player": athlete.get("displayName"),
                "position": (athlete.get("position") or {}).get("abbreviation"),
                "status": item.get("status"),
                "status_code": (item.get("type") or {}).get("name"),
                "date": item.get("date"),
                "body_part": details.get("type"),
                "side": details.get("side"),
                "return_date": details.get("returnDate"),
            })
    return rows


def parse_pickcenter(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Posted lines as ESPN shows them, one row per sportsbook.

    `spread` is from the home side's perspective, as printed ("TB -8.5" is
    -8.5 with TB at home). Shown as context only; never a model input.
    """
    rows = []
    for line in summary.get("pickcenter", []):
        home = line.get("homeTeamOdds") or {}
        away = line.get("awayTeamOdds") or {}
        rows.append({
            "provider": (line.get("provider") or {}).get("name"),
            "details": line.get("details"),
            "home_spread": _float(line.get("spread")),
            "total": _float(line.get("overUnder")),
            "over_odds": _float(line.get("overOdds")),
            "under_odds": _float(line.get("underOdds")),
            "home_moneyline": _float(home.get("moneyLine")),
            "away_moneyline": _float(away.get("moneyLine")),
            "home_spread_odds": _float(home.get("spreadOdds")),
            "away_spread_odds": _float(away.get("spreadOdds")),
        })
    return rows


def parse_predictor(summary: dict[str, Any]) -> dict[str, Any] | None:
    """ESPN FPI's win probabilities (percent), as published."""
    predictor = summary.get("predictor")
    if not predictor:
        return None
    return {
        "home_espn_team_id": (predictor.get("homeTeam") or {}).get("id"),
        "home_win_pct": _float((predictor.get("homeTeam") or {}).get("gameProjection")),
        "away_espn_team_id": (predictor.get("awayTeam") or {}).get("id"),
        "away_win_pct": _float((predictor.get("awayTeam") or {}).get("gameProjection")),
    }


def parse_competitors(summary: dict[str, Any]) -> list[dict[str, Any]]:
    competitions = (summary.get("header") or {}).get("competitions") or [{}]
    return [
        {"espn_team_id": c.get("id"), "abbreviation": (c.get("team") or {}).get("abbreviation"),
         "home_away": c.get("homeAway")}
        for c in competitions[0].get("competitors", [])
    ]


def game_summary(archiver: Archiver, *, event_id: str | int) -> FetchResult:
    """Everything about one game in a single request.

    Keys seen before kickoff: injuries, pickcenter, odds, predictor, gameInfo,
    lastFiveGames, standings. After the game: boxscore, drives, scoringPlays,
    winprobability.
    """
    return fetch(f"{ESPN_SITE_BASE}/summary", source=SOURCE_SITE,
                 archiver=archiver, params={"event": event_id})
