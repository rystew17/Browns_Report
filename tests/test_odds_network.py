"""The Odds API, checked without spending a credit.

Only the events endpoint is called, which the API does not bill. The paid
props call is never made from a test: its market keys are pinned offline in
`test_odds.py`, and a live build logs what each pull cost.

Run with: pytest -m network   (skips when ODDS_API_KEY is not set)
"""

from __future__ import annotations

import pytest

from browns_report.odds import client

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def listing():
    if not client.configured():
        pytest.skip("ODDS_API_KEY is not set in this repo's .env")
    return client.events()


def test_the_events_call_is_free_and_reports_the_allowance(listing):
    assert listing.last == 0, "the events endpoint billed credits"
    assert listing.remaining is not None and listing.remaining >= 0


def test_every_event_names_clubs_the_report_knows(listing):
    from browns_report.teams import CLUBS

    names = {club.name for club in CLUBS}
    assert listing.payload, "no NFL events listed"
    for event in listing.payload:
        assert event["home_team"] in names and event["away_team"] in names, event
