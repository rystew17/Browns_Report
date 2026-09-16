"""The odds client and its spending guardrails, against a fake API.

No test here touches the network: a credit spent by a test is a credit the
reports cannot use. Each rule of `budget.decide` is pinned, and so is the order
of operations in `capture` -- a refused pull must make no paid request, and a
snapshot that already exists must make no request at all.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from browns_report.odds import budget, capture, client, store
from browns_report.sources.http import Archiver

KICKOFF = datetime(2026, 9, 20, 17, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Budget
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("hours, window", [
    (100, "midweek"), (60, "midweek"), (59.9, "late-week"), (6, "late-week"),
    (5.9, "pregame"), (0.5, "pregame"), (0.4, "close"), (0.01, "close"),
    (0, None), (-2, None),
])
def test_windows_are_counted_back_from_kickoff(hours, window):
    assert budget.window_for(KICKOFF - timedelta(hours=hours), KICKOFF) == window


def _pull(game_id="g", window="midweek", when=KICKOFF - timedelta(days=4), cost=5):
    return {"game_id": game_id, "window": window, "pulled_at": when, "credits_last": cost}


def test_each_rule_refuses_in_turn():
    now = KICKOFF - timedelta(hours=70)
    base = dict(now=now, kickoff=KICKOFF, game_id="g", cost=5)
    assert budget.decide(**base, pulls=[], remaining=400).allowed
    assert "kicked off" in budget.decide(**{**base, "now": KICKOFF + timedelta(minutes=1)},
                                         pulls=[], remaining=400).reason
    assert "reused" in budget.decide(**base, pulls=[_pull()], remaining=400).reason
    # Another game's snapshot in the same window does not block this one.
    assert budget.decide(**base, pulls=[_pull(game_id="other")], remaining=400).allowed
    spent = [_pull(game_id=f"x{i}", cost=40) for i in range(3)]
    assert "cap" in budget.decide(**base, pulls=spent, remaining=400).reason
    assert "unknown" in budget.decide(**base, pulls=[], remaining=None).reason
    assert "reserve" in budget.decide(**base, pulls=[], remaining=104).reason
    assert budget.decide(**base, pulls=[], remaining=105).allowed


def test_the_cap_counts_only_this_calendar_month():
    now = datetime(2026, 10, 1, 12, tzinfo=timezone.utc)
    september = [_pull(game_id=f"x{i}", when=datetime(2026, 9, 28, tzinfo=timezone.utc), cost=40)
                 for i in range(3)]
    assert budget.month_spend(september, now) == 0
    assert budget.month_spend(september, datetime(2026, 9, 30, tzinfo=timezone.utc)) == 120


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

PROPS_PAYLOAD = {
    "id": "evt1", "home_team": "Tampa Bay Buccaneers", "away_team": "Cleveland Browns",
    "bookmakers": [{
        "key": "draftkings", "last_update": "2026-09-16T12:00:00Z",
        "markets": [
            {"key": "player_pass_yds", "outcomes": [
                {"name": "Over", "description": "Baker Mayfield", "price": -115, "point": 224.5},
                {"name": "Under", "description": "Baker Mayfield", "price": -105, "point": 224.5}]},
            {"key": "player_anytime_td", "outcomes": [
                {"name": "Yes", "description": "Bucky Irving", "price": 120}]},
            {"key": "player_kicking_points", "outcomes": [
                {"name": "Over", "description": "Chase McLaughlin", "price": -110, "point": 7.5}]},
        ]}],
}


def test_prop_quotes_keep_the_markets_the_projections_answer():
    rows = client.prop_quotes(PROPS_PAYLOAD)
    assert {(r["market"], r["player"], r["side"]) for r in rows} == {
        ("passing_yards", "Baker Mayfield", "over"), ("passing_yards", "Baker Mayfield", "under"),
        ("touchdown", "Bucky Irving", "yes")}
    assert next(r for r in rows if r["side"] == "over")["line"] == 224.5


def test_find_event_matches_full_club_names():
    listing = [{"id": "a", "home_team": "Tampa Bay Buccaneers", "away_team": "Atlanta Falcons"},
               {"id": "b", "home_team": "Tampa Bay Buccaneers", "away_team": "Cleveland Browns"}]
    assert client.find_event(listing, home="TB", away="CLE")["id"] == "b"
    assert client.find_event(listing, home="CLE", away="TB") is None


# ---------------------------------------------------------------------------
# Capture, end to end against a fake API
# ---------------------------------------------------------------------------

@dataclass
class FakeResponse:
    payload: object
    headers: dict
    status_code: int = 200

    @property
    def ok(self):
        return self.status_code < 400

    @property
    def content(self):
        return json.dumps(self.payload).encode()

    @property
    def text(self):
        return self.content.decode()

    def json(self):
        return self.payload


class FakeAPI:
    def __init__(self, remaining=400):
        self.remaining = remaining
        self.calls: list[str] = []

    def __call__(self, url, params=None, timeout=None):
        self.calls.append(url)
        if url.endswith("/events"):
            return FakeResponse([{"id": "evt1", "home_team": "Tampa Bay Buccaneers",
                                  "away_team": "Cleveland Browns"}],
                                {"x-requests-remaining": str(self.remaining),
                                 "x-requests-used": "0", "x-requests-last": "0"})
        self.remaining -= 3
        return FakeResponse(PROPS_PAYLOAD, {"x-requests-remaining": str(self.remaining),
                                            "x-requests-used": "3", "x-requests-last": "3"})

    @property
    def paid(self):
        return [c for c in self.calls if c.endswith("/odds")]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("ODDS_API_KEY", "secret-key-123")
    settings = SimpleNamespace(data_dir=tmp_path, raw_archive_dir=tmp_path / "raw")
    game = SimpleNamespace(game_id="2026_02_CLE_TB", home="TB", away="CLE", kickoff_utc=KICKOFF)
    return settings, game


def test_no_key_makes_no_request(setup, monkeypatch):
    settings, game = setup
    monkeypatch.delenv("ODDS_API_KEY")
    api = FakeAPI()
    result = capture.capture(settings, game, now=KICKOFF - timedelta(hours=70), http=api)
    assert not result.pulled and api.calls == [] and "ODDS_API_KEY" in result.note


def test_a_pull_is_logged_and_its_window_is_never_pulled_twice(setup):
    settings, game = setup
    api = FakeAPI()
    now = KICKOFF - timedelta(hours=70)
    first = capture.capture(settings, game, now=now, http=api,
                            archiver=Archiver(settings.raw_archive_dir))
    assert first.pulled and first.window == "midweek" and len(api.paid) == 1
    logged = store.pull_records(settings.data_dir)
    assert len(logged) == 1 and logged[0]["credits_last"] == 3
    assert logged[0]["credits_remaining"] == 397
    # The key is never written anywhere a page or an archive can show it.
    assert "secret-key-123" not in logged[0]["url"]
    assert all("secret-key-123" not in str(row) for row in first.provenance)
    assert len(store.quotes(settings.data_dir)) == 3

    again = capture.capture(settings, game, now=now + timedelta(hours=1), http=api)
    assert not again.pulled and "reused" in again.note
    # A snapshot that exists costs not even the free call.
    assert len(api.calls) == 2

    later = capture.capture(settings, game, now=KICKOFF - timedelta(hours=40), http=api)
    assert later.pulled and later.window == "late-week" and len(api.paid) == 2


def test_the_reserve_stops_the_paid_call_but_not_the_free_one(setup):
    settings, game = setup
    api = FakeAPI(remaining=102)
    result = capture.capture(settings, game, now=KICKOFF - timedelta(hours=70), http=api)
    assert not result.pulled and "reserve" in result.note
    assert len(api.calls) == 1 and api.paid == []
    assert store.pull_records(settings.data_dir) == []


def test_nothing_is_pulled_after_kickoff(setup):
    settings, game = setup
    api = FakeAPI()
    result = capture.capture(settings, game, now=KICKOFF + timedelta(minutes=5), http=api)
    assert not result.pulled and api.paid == []


def test_a_build_reads_only_snapshots_from_before_its_cutoff(setup):
    settings, game = setup
    api = FakeAPI()
    early = KICKOFF - timedelta(hours=70)
    capture.capture(settings, game, now=early, http=api)
    capture.capture(settings, game, now=KICKOFF - timedelta(hours=40), http=api)
    stamps = sorted(store.quotes(settings.data_dir)["captured_at"].unique())
    assert len(stamps) == 2
    between = stamps[0] + pd.Timedelta(seconds=1)
    shown = store.latest_snapshot(settings.data_dir, game.game_id, as_of=between.to_pydatetime())
    assert set(shown["window"]) == {"midweek"}
    assert store.latest_snapshot(settings.data_dir, game.game_id,
                                 as_of=stamps[0] - pd.Timedelta(seconds=1)).empty
