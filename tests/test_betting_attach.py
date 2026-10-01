"""The betting step of a build, end to end against a fake odds API.

A live build takes a snapshot, logs the slate and the priced props, and judges
every selection. A rebuild of the same report with an earlier cutoff must make
no request, write no ledger row, and show no price captured after its cutoff.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from browns_report.betting import attach as betting_attach
from browns_report.betting import lines, props, verdict
from browns_report.insight import projection as contract
from browns_report.odds import store
from browns_report.projections import engine, players

KICKOFF = pd.Timestamp("2026-09-20 17:00", tz="UTC")

PAYLOAD = {
    "id": "evt1", "home_team": "Tampa Bay Buccaneers", "away_team": "Cleveland Browns",
    "bookmakers": [{"key": "draftkings", "markets": [
        {"key": "player_rush_yds", "outcomes": [
            {"name": "Over", "description": "Bucky Irving", "price": -115, "point": 62.5},
            {"name": "Under", "description": "Bucky Irving", "price": -105, "point": 62.5}]},
        {"key": "player_anytime_td", "outcomes": [
            {"name": "Yes", "description": "Bucky Irving", "price": 120}]},
    ]}],
}


@dataclass
class FakeResponse:
    payload: object
    headers: dict
    status_code: int = 200
    ok: bool = True

    @property
    def content(self):
        return json.dumps(self.payload).encode()

    def json(self):
        return self.payload


class FakeAPI:
    def __init__(self):
        self.calls = []

    def __call__(self, url, params=None, timeout=None):
        self.calls.append(url)
        if url.endswith("/events"):
            return FakeResponse([{"id": "evt1", "home_team": "Tampa Bay Buccaneers",
                                  "away_team": "Cleveland Browns"}],
                                {"x-requests-remaining": "400", "x-requests-last": "0"})
        return FakeResponse(PAYLOAD, {"x-requests-remaining": "398", "x-requests-last": "2",
                                      "x-requests-used": "102"})


def _history():
    return pd.DataFrame([dict(
        game_id="2026_02_CLE_TB", season=2026, week=2, home_team="TB", away_team="CLE",
        kickoff_utc=KICKOFF, finished=False, spread_line=8.5, total_line=41.5,
        home_spread_odds=-108.0, away_spread_odds=-112.0, over_odds=-110.0, under_odds=-110.0,
        home_moneyline=-395.0, away_moneyline=310.0, result=np.nan, total=np.nan)])


def _projection():
    quantiles = {0.1: 19.0, 0.25: 38.0, 0.5: 57.0, 0.75: 80.0, 0.9: 114.0}
    market = players.MarketProjection("rushing_yards", "Rushing yards", "yards", 57.0, 19.0,
                                      114.0, quantiles)
    return players.PlayerProjection(gsis_id="00-1", player="Bucky Irving", team="TB",
                                    position="RB", status=None, games=29, snap_share=0.6,
                                    markets={"rushing_yards": market}, touchdown=0.44)


@pytest.fixture
def build(tmp_path, monkeypatch):
    monkeypatch.setenv("ODDS_API_KEY", "secret-key-123")
    monkeypatch.setattr(engine, "slate", lambda games, frame, season, week: pd.DataFrame([dict(
        game_id="2026_02_CLE_TB", season=2026, week=2, home_team="TB", away_team="CLE",
        kickoff_utc=KICKOFF, projected_margin=3.9, projected_total=43.2)]))
    record = contract.Disagreement(low=4.5, high=6.0, games=169, model_side_rate=0.491,
                                   model_error=11.3, market_error=10.4)
    game = contract.ProjectedGame(home="TB", away="CLE", margin=3.9, win_probability=0.61,
                                  total=43.2, market_margin=8.5, disagreement=record)
    detail = SimpleNamespace(
        game=game, cover_probability=0.304, push_probability=0.0, over_probability=0.551,
        total_push_probability=0.0,
        frame=None, backtest=SimpleNamespace(total_error=10.63, market_total_error=10.51,
                                             win_log_loss=0.624, market_win_log_loss=0.612,
                                             first_season=2012, last_season=2025, games=3829))
    settings = SimpleNamespace(data_dir=tmp_path, raw_archive_dir=tmp_path / "raw")
    fixture_game = SimpleNamespace(game_id="2026_02_CLE_TB", home="TB", away="CLE", season=2026,
                                   week=2, kickoff_utc=KICKOFF.to_pydatetime())
    corpus = SimpleNamespace(manifest=lambda name: {
        "fetched_at": (KICKOFF - pd.Timedelta(hours=71)).isoformat()})

    def run(*, live, as_of, now, api):
        data = SimpleNamespace(projection_detail=detail, game_history=_history(),
                               player_projections=[_projection()], player_rows=None,
                               projection_provenance=[])
        bundle = SimpleNamespace(live=live, as_of=as_of, game=fixture_game)
        warnings = betting_attach.attach(settings, bundle, data, corpus=corpus, now=now, http=api)
        return data, warnings
    return settings, run


def test_a_live_build_snapshots_logs_and_judges(build):
    settings, run = build
    api = FakeAPI()
    now = (KICKOFF - pd.Timedelta(hours=70)).to_pydatetime()
    data, warnings = run(live=True, as_of=now, now=now, api=api)
    view = data.betting
    assert warnings == [] and len(api.calls) == 2
    assert len(lines.load(settings.data_dir)) == 1
    assert len(props.load(settings.data_dir)) == 2
    assert [r["market"] for r in view.game_rows] == ["Spread"] * 2 + ["Total"] * 2 + ["Moneyline"] * 2
    assert all(r["verdict"].label == "No" for r in view.game_rows)
    assert {r["verdict"].label for r in view.prop_rows} == {"Not measured"}
    assert view.snapshot_window == "midweek" and view.credits["windows"] == ["midweek"]
    assert view.summary.startswith("Nothing to bet")
    assert any(row["sha256"] for row in data.projection_provenance)
    assert all("secret-key-123" not in str(row) for row in data.projection_provenance)


def test_a_live_build_shows_the_snapshot_it_took_after_its_cutoff(build):
    """The first cloud build: cutoff at the start, snapshot a minute later."""
    settings, run = build
    cutoff = (KICKOFF - pd.Timedelta(hours=70)).to_pydatetime()
    later = cutoff + pd.Timedelta(minutes=1).to_pytimedelta()
    data, _ = run(live=True, as_of=cutoff, now=later, api=FakeAPI())
    assert data.betting.prop_rows and data.betting.snapshot_window == "midweek"
    assert len(props.load(settings.data_dir)) == 2


def test_a_rebuild_spends_nothing_writes_nothing_and_sees_only_its_past(build):
    settings, run = build
    live_api = FakeAPI()
    taken = (KICKOFF - pd.Timedelta(hours=70)).to_pydatetime()
    run(live=True, as_of=taken, now=taken, api=live_api)
    ledgers = (len(lines.load(settings.data_dir)), len(props.load(settings.data_dir)))

    rebuild_api = FakeAPI()
    earlier = (KICKOFF - pd.Timedelta(hours=80)).to_pydatetime()
    data, _ = run(live=False, as_of=earlier, now=taken, api=rebuild_api)
    assert rebuild_api.calls == []
    assert (len(lines.load(settings.data_dir)), len(props.load(settings.data_dir))) == ledgers
    assert data.betting.prop_rows == [] and data.betting.snapshot_window is None
    # The game lines are still judged: their prices come with the schedule.
    assert len(data.betting.game_rows) == 6
    assert len(store.pull_records(settings.data_dir)) == 1
