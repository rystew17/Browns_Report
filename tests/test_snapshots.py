from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from browns_report.ingest import snapshots
from browns_report.sources.http import FetchResult
from browns_report.sources.injury_reports import ClubReport

UTC = timezone.utc


def _source(url: str = "https://www.clevelandbrowns.com/team/injury-report/") -> FetchResult:
    return FetchResult(url=url, source="club_site", fetched_at=datetime(2026, 9, 16, 21, tzinfo=UTC),
                       http_status=200, content=b"<html/>", sha256="a" * 64,
                       archive_path=Path("data/raw/club_site/aa/x.gz"), elapsed_seconds=0.2)


def _report(status: str) -> list[ClubReport]:
    return [ClubReport(club="CLE", club_label="Cleveland Browns", practice_days=["Wed"],
                       rows=[{"player": "A", "practice": [("Wed", status)]}])]


def test_round_trip_keeps_payload_and_provenance(tmp_path):
    taken = datetime(2026, 9, 16, 21, 5, tzinfo=UTC)
    path = snapshots.save(tmp_path, kind="club_injuries", key="CLE", season=2026,
                          payload=_report("DNP"), sources=[_source()], taken_at=taken)
    (snap,) = snapshots.history(tmp_path, kind="club_injuries", key="CLE", season=2026)
    assert snap.path == path and snap.taken_at == taken
    assert snap.payload[0]["club"] == "CLE"
    assert snap.payload[0]["rows"][0]["practice"] == [["Wed", "DNP"]]
    assert snap.provenance[0]["sha256"] == "a" * 64


def test_latest_respects_the_cutoff(tmp_path):
    wednesday = datetime(2026, 9, 16, 21, tzinfo=UTC)
    for offset, status in [(0, "DNP"), (1, "LP"), (2, "FP")]:
        snapshots.save(tmp_path, kind="club_injuries", key="CLE", season=2026,
                       payload=_report(status), sources=[_source()],
                       taken_at=wednesday + timedelta(days=offset))
    thursday_night = wednesday + timedelta(days=1, hours=3)
    snap = snapshots.latest(tmp_path, kind="club_injuries", key="CLE", season=2026,
                            as_of=thursday_night)
    assert snap.payload[0]["rows"][0]["practice"] == [["Wed", "LP"]]
    assert snapshots.latest(tmp_path, kind="club_injuries", key="CLE", season=2026,
                            as_of=wednesday - timedelta(seconds=1)) is None


def test_keys_do_not_mix(tmp_path):
    taken = datetime(2026, 9, 16, 21, tzinfo=UTC)
    snapshots.save(tmp_path, kind="espn_depth", key="CLE", season=2026, payload=[1],
                   sources=[_source()], taken_at=taken)
    snapshots.save(tmp_path, kind="espn_depth", key="TB", season=2026, payload=[2],
                   sources=[_source()], taken_at=taken)
    assert [s.payload for s in snapshots.history(
        tmp_path, kind="espn_depth", key="TB", season=2026)] == [[2]]


def test_unknown_kind_is_refused(tmp_path):
    with pytest.raises(ValueError):
        snapshots.save(tmp_path, kind="rumors", key="CLE", season=2026, payload=[],
                       sources=[])
