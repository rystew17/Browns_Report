"""The Odds API, for the one game being reported on.

The key is shared with the Guardians report and the free tier is 500 credits a
month, so this module is built around not spending them:

* Game lines (spreads, totals, moneylines) are never requested. nflverse's
  schedule file carries all three, with prices, for free, and refreshes every
  few minutes.
* Finding the game uses the events endpoint, which costs nothing and still
  reports the remaining allowance in its headers -- so every paid call is
  preceded by a free one that says whether it can be afforded.
* The paid call asks for five player-prop markets, in one region, for one
  event. The API bills one credit per market per region returned, so it costs
  at most five.

The key never leaves this module in a URL that is stored: requests carry it as
a parameter, and anything written to the archive or the audit table uses the
URL with the key removed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

import requests

from browns_report import config as _config  # noqa: F401 -- loads .env
from browns_report.teams import BY_ABBR

BASE = "https://api.the-odds-api.com/v4"
SPORT = "americanfootball_nfl"
REGION = "us"
TIMEOUT = 20

# Their market keys, mapped to the player projection markets that answer them.
PROP_MARKETS = {
    "player_pass_yds": "passing_yards",
    "player_rush_yds": "rushing_yards",
    "player_reception_yds": "receiving_yards",
    "player_receptions": "receptions",
    "player_anytime_td": "touchdown",
}
# Credits a props pull can cost: one per market per region.
PROP_PULL_COST = len(PROP_MARKETS)


class OddsAPIError(RuntimeError):
    """Raised with something a person can act on."""


@dataclass(frozen=True)
class Response:
    payload: Any
    content: bytes
    url: str                      # with the key removed
    status: int
    fetched_at: datetime
    remaining: int | None
    used: int | None
    last: int | None              # what this request cost


Getter = Callable[..., requests.Response]


def api_key() -> str:
    return os.environ.get("ODDS_API_KEY", "").strip()


def configured() -> bool:
    return bool(api_key())


def _as_int(headers, name: str) -> int | None:
    try:
        return int(float(headers.get(name, "")))
    except (TypeError, ValueError):
        return None


def _redacted(path: str, params: dict[str, Any]) -> str:
    query = "&".join(f"{k}={v}" for k, v in sorted(params.items()))
    return f"{BASE}{path}?{query}" if query else f"{BASE}{path}"


def get(path: str, params: dict[str, Any], *, http: Getter = requests.get) -> Response:
    key = api_key()
    if not key:
        raise OddsAPIError("No ODDS_API_KEY set. Add ODDS_API_KEY=... to this repo's .env "
                           "(the same key the Guardians report uses).")
    try:
        response = http(f"{BASE}{path}", params={**params, "apiKey": key}, timeout=TIMEOUT)
    except requests.RequestException as exc:
        raise OddsAPIError(f"Could not reach the odds API: {exc}") from exc
    if response.status_code == 401:
        raise OddsAPIError("The odds API rejected the key. Check ODDS_API_KEY.")
    if response.status_code == 429:
        raise OddsAPIError("The odds API allowance is spent for this month.")
    if not response.ok:
        raise OddsAPIError(f"The odds API returned {response.status_code}: "
                           f"{response.text[:160]}")
    headers = response.headers
    return Response(payload=response.json(), content=response.content,
                    url=_redacted(path, params), status=response.status_code,
                    fetched_at=datetime.now(timezone.utc),
                    remaining=_as_int(headers, "x-requests-remaining"),
                    used=_as_int(headers, "x-requests-used"),
                    last=_as_int(headers, "x-requests-last"))


def events(*, http: Getter = requests.get) -> Response:
    """Every upcoming NFL event. Free: it does not count against the allowance."""
    return get(f"/sports/{SPORT}/events", {"dateFormat": "iso"}, http=http)


def find_event(listing: list[dict], *, home: str, away: str) -> dict | None:
    """The event for this game, matched on the full club names the API uses."""
    home_name, away_name = BY_ABBR[home].name, BY_ABBR[away].name
    for event in listing or []:
        if event.get("home_team") == home_name and event.get("away_team") == away_name:
            return event
    return None


def event_props(event_id: str, *, http: Getter = requests.get) -> Response:
    """The five prop markets for one event. Costs up to PROP_PULL_COST credits."""
    return get(f"/sports/{SPORT}/events/{event_id}/odds",
               {"regions": REGION, "markets": ",".join(PROP_MARKETS),
                "oddsFormat": "american", "dateFormat": "iso"}, http=http)


def prop_quotes(payload: dict) -> list[dict]:
    """Flatten an event-odds payload into one row per price.

    Player props arrive with the player in `description` and the side in
    `name` ("Over", "Under", or "Yes" for an anytime touchdown). A row the
    projections cannot answer -- an unknown market key -- is dropped here
    rather than carried as a price with nothing to compare it against.
    """
    rows = []
    for book in (payload or {}).get("bookmakers", []):
        for market in book.get("markets", []):
            ours = PROP_MARKETS.get(market.get("key"))
            if ours is None:
                continue
            for outcome in market.get("outcomes", []):
                player = outcome.get("description")
                side = str(outcome.get("name", "")).lower()
                price = outcome.get("price")
                if not player or price is None or side not in ("over", "under", "yes", "no"):
                    continue
                rows.append({"book": book.get("key"), "market": ours, "player": player,
                             "side": side, "line": outcome.get("point"),
                             "american": float(price),
                             "book_updated": book.get("last_update")})
    return rows
