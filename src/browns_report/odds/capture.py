"""Take a props snapshot for a game, if the budget allows it.

The order of operations is the guardrail, so it is spelled out:

1. No key, no request.
2. The free events call finds the game and reads the remaining allowance.
3. `budget.decide` rules on kickoff, window, monthly cap and reserve.
4. Only then the paid call -- and its cost is logged *before* the prices are
   parsed, so a parsing bug can never hide what was spent.

Nothing here raises for a budget refusal or a missing key: the report builds
without prices and says why.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import requests

from browns_report.odds import budget, client, store
from browns_report.sources.http import Archiver

SOURCE = "odds_api"


@dataclass
class Capture:
    pulled: bool
    window: str | None
    note: str
    remaining: int | None = None
    provenance: list[dict] = field(default_factory=list)


def capture(settings, game, *, now: datetime | None = None,
            http=requests.get, archiver: Archiver | None = None) -> Capture:
    # One clock for the window decision and the snapshot's stamp, so the
    # snapshot is filed under the window that allowed it.
    now = now or datetime.now(timezone.utc)
    if not client.configured():
        return Capture(False, None, "no ODDS_API_KEY in .env, so no prop prices were requested")
    if game.kickoff_utc is None:
        return Capture(False, None, "the game has no kickoff time yet")
    window = budget.window_for(now, game.kickoff_utc)
    pulls = store.pull_records(settings.data_dir)
    # Checked before the free call too: a snapshot that exists needs no request
    # of any kind.
    if window is not None and any(p["game_id"] == game.game_id and p["window"] == window
                                  for p in pulls):
        return Capture(False, window, f"the {window} snapshot for this game already exists "
                                      f"and is reused")
    try:
        listing = client.events(http=http)
    except client.OddsAPIError as exc:
        return Capture(False, window, str(exc))
    event = client.find_event(listing.payload, home=game.home, away=game.away)
    if event is None:
        return Capture(False, window, "the books have not posted this game yet",
                       remaining=listing.remaining)
    decision = budget.decide(now=now, kickoff=game.kickoff_utc, game_id=game.game_id,
                             pulls=pulls, remaining=listing.remaining,
                             cost=client.PROP_PULL_COST)
    if not decision.allowed:
        return Capture(False, decision.window, decision.reason, remaining=listing.remaining)

    try:
        response = client.event_props(event["id"], http=http)
    except client.OddsAPIError as exc:
        return Capture(False, decision.window, str(exc), remaining=listing.remaining)
    archiver = archiver or Archiver(settings.raw_archive_dir)
    digest, _ = archiver.store(SOURCE, response.content)
    store.record_pull(settings.data_dir, {
        "game_id": game.game_id, "window": decision.window, "pulled_at": now,
        "event_id": event["id"], "credits_last": response.last,
        "credits_remaining": response.remaining, "credits_used": response.used,
        "url": response.url, "sha256": digest, "byte_count": len(response.content),
    })
    rows = [{**row, "game_id": game.game_id, "window": decision.window,
             "captured_at": now}
            for row in client.prop_quotes(response.payload)]
    store.record_quotes(settings.data_dir, rows)
    return Capture(True, decision.window,
                   f"{decision.window} snapshot taken: {len(rows)} prices for "
                   f"{response.last if response.last is not None else '?'} credits, "
                   f"{response.remaining} remaining",
                   remaining=response.remaining,
                   provenance=[provenance_row(response.url, now, response.status,
                                              digest, len(response.content))])


def provenance_row(url, fetched_at, status, sha256, byte_count) -> dict:
    return {"kind": "corpus", "dataset": "odds_api props", "season": None, "url": url,
            "source": SOURCE, "fetched_at": fetched_at.isoformat() if hasattr(fetched_at, "isoformat") else fetched_at,
            "http_status": status, "sha256": sha256, "byte_count": byte_count}


def snapshot_provenance(data_dir, game_id: str, captured_at) -> list[dict]:
    """The audit row for the snapshot a build displays."""
    frame = store.pulls(data_dir)
    if not len(frame):
        return []
    match = frame[(frame["game_id"] == game_id) & (frame["pulled_at"] == captured_at)]
    return [provenance_row(r.url, r.pulled_at, 200, r.sha256, r.byte_count)
            for r in match.itertuples()]
