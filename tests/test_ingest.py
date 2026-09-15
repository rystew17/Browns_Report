"""Corpus, boundaries, game lookup and venues -- all offline."""

from __future__ import annotations

import hashlib
import io
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from browns_report.ingest import boundaries as b
from browns_report.ingest.corpus import Corpus, CorpusIntegrityError
from browns_report.ingest.game import find_game, game_by_id
from browns_report.sources import nflverse
from browns_report.sources.http import FetchResult
from browns_report.venues import VENUES, forecast_applies

UTC = timezone.utc


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------


class FakeDownloader:
    """Serves small parquet files and counts requests."""

    def __init__(self, unpublished: set[tuple[str, int | None]] = frozenset()):
        self.calls: list[tuple[str, int | None]] = []
        self.unpublished = set(unpublished)
        self.version = 1

    def __call__(self, name, season, path: Path) -> FetchResult:
        self.calls.append((name, season))
        if (name, season) in self.unpublished:
            raise nflverse.DatasetNotPublished(f"{name} {season}")
        buffer = io.BytesIO()
        pd.DataFrame({"season": [season or 0], "version": [self.version],
                      "x": [1.5]}).to_parquet(buffer)
        content = buffer.getvalue()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return FetchResult(url=f"https://example/{name}/{season}", source="nflverse",
                           fetched_at=datetime.now(UTC), http_status=200,
                           content=content, sha256=hashlib.sha256(content).hexdigest(),
                           archive_path=path, elapsed_seconds=0.0)


class Clock:
    def __init__(self, now: datetime):
        self.now = now

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def clock():
    return Clock(datetime(2026, 9, 14, 12, tzinfo=UTC))


def test_past_season_is_fetched_once(tmp_path, clock):
    fake = FakeDownloader()
    corpus = Corpus(tmp_path, downloader=fake, clock=clock, current_season=2026)
    corpus.read("pbp", 2025)
    clock.now += timedelta(days=30)
    corpus.read("pbp", 2025)
    assert fake.calls == [("pbp", 2025)]


def test_current_season_refreshes_after_max_age(tmp_path, clock):
    fake = FakeDownloader()
    corpus = Corpus(tmp_path, downloader=fake, clock=clock, current_season=2026,
                    max_age=timedelta(hours=6))
    corpus.read("pbp", 2026)
    clock.now += timedelta(hours=5)
    corpus.read("pbp", 2026)
    assert len(fake.calls) == 1
    clock.now += timedelta(hours=2)
    fake.version = 2
    frame = corpus.read("pbp", 2026)
    assert len(fake.calls) == 2
    assert frame["version"].iloc[0] == 2


def test_non_seasonal_file_refreshes_on_the_same_clock(tmp_path, clock):
    fake = FakeDownloader()
    corpus = Corpus(tmp_path, downloader=fake, clock=clock, current_season=2026)
    corpus.read("schedules")
    clock.now += timedelta(hours=7)
    corpus.read("schedules")
    assert fake.calls == [("schedules", None), ("schedules", None)]


def test_unpublished_file_is_marked_and_not_asked_again_soon(tmp_path, clock):
    fake = FakeDownloader(unpublished={("ftn_charting", 2026)})
    corpus = Corpus(tmp_path, downloader=fake, clock=clock, current_season=2026)
    assert corpus.read("ftn_charting", 2026).empty
    corpus.read("ftn_charting", 2026)
    assert fake.calls == [("ftn_charting", 2026)]
    clock.now += timedelta(hours=7)
    corpus.read("ftn_charting", 2026)
    assert len(fake.calls) == 2


def test_multi_season_read_skips_unpublished_and_concatenates(tmp_path, clock):
    fake = FakeDownloader(unpublished={("ftn_charting", 2026)})
    corpus = Corpus(tmp_path, downloader=fake, clock=clock, current_season=2026)
    frame = corpus.read("ftn_charting", [2024, 2025, 2026], columns=["season"])
    assert sorted(frame["season"]) == [2024, 2025]
    assert list(frame.columns) == ["season"]


def test_altered_file_is_refused(tmp_path, clock):
    fake = FakeDownloader()
    corpus = Corpus(tmp_path, downloader=fake, clock=clock, current_season=2026)
    corpus.read("pbp", 2025)
    path = corpus.path("pbp", 2025)
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(CorpusIntegrityError):
        corpus.read("pbp", 2025)


def test_provenance_lists_what_was_read(tmp_path, clock):
    fake = FakeDownloader()
    corpus = Corpus(tmp_path, downloader=fake, clock=clock, current_season=2026)
    corpus.read("pbp", [2025, 2026])
    corpus.read("players")
    rows = corpus.provenance()
    assert [(r["dataset"], r["season"]) for r in rows] == [
        ("pbp", 2025), ("pbp", 2026), ("players", None)]
    assert all(len(r["sha256"]) == 64 for r in rows)


# ---------------------------------------------------------------------------
# Boundaries
# ---------------------------------------------------------------------------


def test_kickoff_converts_eastern_to_utc_across_daylight_saving():
    assert b.kickoff_utc("2026-09-13", "13:00") == datetime(2026, 9, 13, 17, tzinfo=UTC)
    assert b.kickoff_utc("2027-01-03", "13:00") == datetime(2027, 1, 3, 18, tzinfo=UTC)
    assert b.kickoff_utc("2026-09-13", None) is None


def _schedule() -> pd.DataFrame:
    return pd.DataFrame([
        # preseason, scored
        dict(game_id="2026_PRE", game_type="PRE", gameday="2026-08-20", gametime="19:00",
             home_score=20, away_score=17),
        # finished regular season
        dict(game_id="2026_01_CLE_JAX", game_type="REG", gameday="2026-09-13",
             gametime="13:00", home_score=34, away_score=10),
        # scored but kicked off two hours before the build: may still be live
        dict(game_id="2026_01_LIVE", game_type="REG", gameday="2026-09-14",
             gametime="20:15", home_score=7, away_score=3),
        # not played
        dict(game_id="2026_02_CLE_TB", game_type="REG", gameday="2026-09-20",
             gametime="13:00", home_score=None, away_score=None),
    ])


def test_finished_games_exclude_preseason_live_and_unplayed():
    as_of = datetime(2026, 9, 15, 2, 15, tzinfo=UTC)  # 22:15 ET on the 14th
    ids = set(b.finished_games(_schedule(), as_of=as_of)["game_id"])
    assert ids == {"2026_01_CLE_JAX"}


def test_live_game_counts_once_the_buffer_has_passed():
    as_of = datetime(2026, 9, 15, 5, 30, tzinfo=UTC)
    ids = set(b.finished_games(_schedule(), as_of=as_of)["game_id"])
    assert ids == {"2026_01_CLE_JAX", "2026_01_LIVE"}


def test_a_scored_game_without_play_by_play_is_held_back():
    finished = pd.DataFrame({"game_id": ["a", "b", "c"]})
    kept, waiting = b.with_play_by_play(finished, ["a", "c", "zzz"])
    assert list(kept["game_id"]) == ["a", "c"]
    assert waiting == ["b"]


def test_competitive_plays_and_snaps():
    pbp = pd.DataFrame({"game_id": ["a", "a", "b", "c"],
                        "season_type": ["REG", "REG", "POST", "PRE"]})
    assert list(b.competitive_plays(pbp, ["a", "c"]).index) == [0, 1]
    snaps = pd.DataFrame({"game_id": ["a", "b"], "game_type": ["REG", "PRE"]})
    assert list(b.competitive_snaps(snaps, ["a", "b"])["game_id"]) == ["a"]


def test_snapshot_at_takes_each_teams_latest_before_the_cutoff():
    depth = pd.DataFrame({
        "team": ["CLE", "CLE", "CLE", "TB", "TB"],
        "dt": ["2026-09-12T11:36:06Z", "2026-09-13T12:42:08Z", "2026-09-14T13:53:31Z",
               "2026-09-10T08:00:00Z", "2026-09-13T09:00:00Z"],
        "player": ["old", "keep", "future", "tb_old", "tb_keep"],
    })
    got = b.snapshot_at(depth, as_of=datetime(2026, 9, 13, 17, tzinfo=UTC))
    assert sorted(got["player"]) == ["keep", "tb_keep"]


# ---------------------------------------------------------------------------
# Game lookup
# ---------------------------------------------------------------------------


def _browns_schedule() -> pd.DataFrame:
    base = dict(season=2026, game_type="REG", location="Home", roof="outdoors",
                surface="grass", referee=None, div_game=0, total_line=40.5,
                home_moneyline=None, away_moneyline=None, weekday="Sunday")
    rows = [
        dict(game_id="2026_01_CLE_JAX", week=1, gameday="2026-09-13", gametime="13:00",
             away_team="CLE", home_team="JAX", away_score=10, home_score=34,
             away_rest=7, home_rest=7, spread_line=6.0, espn=401872922.0,
             stadium_id="JAX00", stadium="EverBank Stadium"),
        dict(game_id="2026_02_CLE_TB", week=2, gameday="2026-09-20", gametime="13:00",
             away_team="CLE", home_team="TB", away_score=None, home_score=None,
             away_rest=7, home_rest=7, spread_line=8.5, espn=401872935.0,
             stadium_id="TAM00", stadium="Raymond James Stadium",
             home_moneyline=-375.0, away_moneyline=295.0),
        dict(game_id="2026_04_PIT_CLE", week=4, gameday="2026-10-01", gametime="20:15",
             away_team="PIT", home_team="CLE", away_score=None, home_score=None,
             away_rest=4, home_rest=4, spread_line=None, espn=None,
             stadium_id="CLE00", stadium="Huntington Bank Field", weekday="Thursday",
             div_game=1),
        dict(game_id="2026_12_LV_CLE", week=12, gameday="2026-11-29", gametime="13:00",
             away_team="LV", home_team="CLE", away_score=None, home_score=None,
             away_rest=7, home_rest=14, spread_line=None, espn=None,
             stadium_id="CLE00", stadium="Huntington Bank Field"),
    ]
    return pd.DataFrame([{**base, **row} for row in rows])


def test_monday_build_finds_the_next_game():
    game = find_game(_browns_schedule(), team="CLE", on=date(2026, 9, 14))
    assert game.game_id == "2026_02_CLE_TB"
    assert (game.opponent, game.is_home, game.label) == ("TB", False, "CLE at TB")
    assert game.espn_event_id == "401872935"
    assert game.kickoff_utc == datetime(2026, 9, 20, 17, tzinfo=UTC)


def test_spread_is_read_from_the_home_side():
    game = find_game(_browns_schedule(), team="CLE", on=date(2026, 9, 14))
    assert game.spread_line == 8.5
    assert game.team_expected_margin == -8.5


def test_thursday_game_and_divisional_flag():
    game = game_by_id(_browns_schedule(), "2026_04_PIT_CLE", team="CLE")
    assert game.is_home and game.divisional and game.team_rest == 4
    assert game.espn_event_id is None and game.spread_line is None


def test_bye_week_is_no_game_not_the_next_one():
    with pytest.raises(LookupError):
        find_game(_browns_schedule(), team="CLE", on=date(2026, 11, 16))


# ---------------------------------------------------------------------------
# Venues
# ---------------------------------------------------------------------------

# Every stadium_id on the 2026 schedule, as served on 2026-09-14.
SCHEDULE_2026_STADIUMS = [
    "ATL97", "BAL00", "BOS00", "BUF00", "CAR00", "CHI98", "CIN00", "CLE00", "DAL00",
    "DEN00", "DET00", "GNB00", "HOU00", "IND00", "JAX00", "KAN00", "LAX01", "LON00",
    "LON02", "MAD01", "MEL00", "MEX00", "MIA00", "MIN01", "MUN01", "NAS00", "NOR00",
    "NYC01", "PAR00", "PHI00", "PHO00", "PIT00", "RIO00", "SEA00", "SFO01", "TAM00",
    "VEG00", "WAS00",
]


def test_every_2026_stadium_has_a_location():
    assert not set(SCHEDULE_2026_STADIUMS) - set(VENUES)


@pytest.mark.parametrize("stadium, roof, expected", [
    ("TAM00", "outdoors", True),
    ("NOR00", "dome", False),
    ("DAL00", "closed", False),
    ("DAL00", "", True),        # retractable, not yet decided
    ("DAL00", "open", True),
    ("LON00", "outdoors", False),  # no NWS coverage abroad
    ("XXX00", "outdoors", False),
])
def test_forecast_applies(stadium, roof, expected):
    assert forecast_applies(stadium, roof) is expected
