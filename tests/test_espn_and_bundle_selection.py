"""ESPN summary parsers (saved W2 summary) and snapshot selection for a game."""

from __future__ import annotations

import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from browns_report.ingest import snapshots
from browns_report.ingest.preview import club_reports_for_game, kickoff_hour, nfl_rows_for_game
from browns_report.sources import espn
from browns_report.teams import abbr_for
from tests.test_ingest import _browns_schedule
from browns_report.ingest.game import game_by_id

UTC = timezone.utc
FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def summary():
    return json.loads(gzip.decompress(
        (FIXTURES / "espn_summary_401872935.json.gz").read_bytes()))


@pytest.fixture
def w2():
    return game_by_id(_browns_schedule(), "2026_02_CLE_TB", team="CLE")


def test_pickcenter(summary):
    (line, *_) = espn.parse_pickcenter(summary)
    assert line["provider"] == "DraftKings"
    assert line["details"] == "TB -8.5"
    assert (line["home_spread"], line["total"]) == (-8.5, 40.5)
    assert (line["home_moneyline"], line["away_moneyline"]) == (-375.0, 295.0)


def test_predictor(summary):
    assert espn.parse_predictor(summary) == {
        "home_espn_team_id": "27", "home_win_pct": 77.6,
        "away_espn_team_id": "5", "away_win_pct": 22.2}


def test_competitors(summary):
    got = {c["abbreviation"]: c["home_away"] for c in espn.parse_competitors(summary)}
    assert got == {"TB": "home", "CLE": "away"}


def test_summary_injuries_have_ids_statuses_and_known_clubs(summary):
    rows = espn.parse_summary_injuries(summary)
    assert rows
    assert {abbr_for(r["espn_team"]) for r in rows} <= {"CLE", "TB"}
    assert all(r["espn_id"] and r["status"] and r["status_code"] for r in rows)


# -- selection --------------------------------------------------------------

def _snap(kind, payload, tmp_path, key="CLE"):
    path = snapshots.save(tmp_path, kind=kind, key=key, season=2026, payload=payload,
                          sources=[], taken_at=datetime(2026, 9, 16, 21, tzinfo=UTC))
    return snapshots.history(tmp_path, kind=kind, key=key, season=2026)[-1]


def test_last_weeks_club_report_is_not_this_games(tmp_path, w2):
    stale = _snap("club_injuries", {"reports": [{"club": "CLE"}, {"club": "JAX"}]}, tmp_path)
    assert club_reports_for_game(stale, w2) is None
    fresh = _snap("club_injuries", {"reports": [{"club": "CLE"}, {"club": "TB"}]},
                  tmp_path / "b")
    assert [r["club"] for r in club_reports_for_game(fresh, w2)] == ["CLE", "TB"]


def test_nfl_com_rows_need_the_week_and_the_matchup(tmp_path, w2):
    rows = [{"matchup": ["CLE", "TB"], "player": "a"},
            {"matchup": ["NE", "SEA"], "player": "b"}]
    assert nfl_rows_for_game(_snap("nfl_injuries", {"week": 1, "rows": rows}, tmp_path, "league"), w2) is None
    got = nfl_rows_for_game(_snap("nfl_injuries", {"week": 2, "rows": rows}, tmp_path / "b", "league"), w2)
    assert [r["player"] for r in got] == ["a"]


def test_kickoff_hour():
    rows = [{"start": "2026-09-20T12:00:00-04:00", "temperature_f": 85},
            {"start": "2026-09-20T13:00:00-04:00", "temperature_f": 87}]
    kickoff = datetime(2026, 9, 20, 17, tzinfo=UTC)
    assert kickoff_hour(rows, kickoff)["temperature_f"] == 87
    assert kickoff_hour(rows, datetime(2026, 9, 21, 17, tzinfo=UTC)) is None
