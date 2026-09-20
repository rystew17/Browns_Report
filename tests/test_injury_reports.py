"""Injury report parsers, against pages saved on 2026-09-14 (Week 1)."""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from browns_report.sources import injury_reports as ir
from browns_report.teams import CLUBS, abbr_for

FIXTURES = Path(__file__).parent / "fixtures"


def _html(name: str) -> str:
    return gzip.decompress((FIXTURES / name).read_bytes()).decode("utf-8")


@pytest.fixture(scope="module")
def club_reports():
    return ir.parse_club_site(_html("team_site_injuries_cle_2026w1.html.gz"))


@pytest.fixture(scope="module")
def nfl_rows():
    return ir.parse_nfl_com(_html("nfl_com_injuries_2026w1.html.gz"))


# -- normalization ----------------------------------------------------------

@pytest.mark.parametrize("raw, code", [
    ("LP", "LP"), ("dnp", "DNP"), ("FP", "FP"),
    ("(-)", None), ("", None),
    ("Did Not Participate In Practice", "DNP"),
    ("Limited Participation in Practice", "LP"),
    ("Full Participation in Practice", "FP"),
])
def test_practice_codes(raw, code):
    assert ir.normalize_practice(raw) == code


@pytest.mark.parametrize("raw, status", [
    ("QUESTIONABLE", "Questionable"), ("Out", "Out"), ("(-)", None), ("", None),
    ("UNSPECIFIED", "Unspecified"),
])
def test_game_status(raw, status):
    assert ir.normalize_game_status(raw) == status


@pytest.mark.parametrize("nothing", [None, float("nan")])
def test_a_field_a_source_left_empty_is_read_as_nothing_published(nothing):
    """A gap in a parquet column arrives as NaN, which is truthy: it stopped
    the closing build on 2026-09-20."""
    assert ir.normalize_practice(nothing) is None
    assert ir.normalize_game_status(nothing) is None


# -- club site --------------------------------------------------------------

def test_club_site_carries_both_clubs_in_the_matchup(club_reports):
    assert [r.club for r in club_reports] == ["CLE", "JAX"]
    assert all(r.practice_days == ["Wed", "Thu", "Fri"] for r in club_reports)
    assert [len(r.rows) for r in club_reports] == [4, 4]


def test_club_site_rows_read_left_to_right(club_reports):
    browns = {row["player"]: row for row in club_reports[0].rows}
    brailsford = browns["Parker Brailsford"]
    assert brailsford["position"] == "C"
    assert brailsford["injury"] == "Thumb"
    assert brailsford["practice"] == [("Wed", "LP"), ("Thu", "LP"), ("Fri", "LP")]
    assert brailsford["game_status"] == "Questionable"
    assert browns["Maliek Collins"]["game_status"] is None

    jaguars = {row["player"]: row for row in club_reports[1].rows}
    assert jaguars["LeQuint Allen Jr."]["practice"] == [
        ("Wed", "DNP"), ("Thu", "LP"), ("Fri", "LP")]


def test_practice_days_come_from_the_header_not_an_assumption():
    html = """
    <div class="nfl-o-injury-report__container">
      <span class="nfl-o-injury-report__club-name">Kansas City Chiefs</span>
      <table><thead><tr><th>Player</th><th>Position</th><th>Injury</th>
        <th>Thu</th><th>Fri</th><th>Sat</th><th>Game Status</th></tr></thead>
      <tbody><tr><td>A Player</td><td>WR</td><td>Hamstring</td>
        <td>DNP</td><td>LP</td><td>FP</td><td>(-)</td></tr></tbody></table>
    </div>"""
    (report,) = ir.parse_club_site(html)
    assert report.club == "KC"
    assert report.rows[0]["practice"] == [("Thu", "DNP"), ("Fri", "LP"), ("Sat", "FP")]


def test_an_unrecognized_table_is_skipped_not_guessed():
    html = """
    <div class="nfl-o-injury-report__container">
      <span class="nfl-o-injury-report__club-name">Cleveland Browns</span>
      <table><thead><tr><th>Name</th><th>Status</th></tr></thead>
      <tbody><tr><td>X</td><td>Y</td></tr></tbody></table>
    </div>"""
    assert ir.parse_club_site(html) == []


# -- NFL.com ----------------------------------------------------------------

def test_nfl_com_week(nfl_rows):
    assert ir.nfl_com_week(_html("nfl_com_injuries_2026w1.html.gz")) == 1


def test_nfl_com_rows_carry_game_context(nfl_rows):
    assert len({r["club"] for r in nfl_rows}) == 32
    assert all(r["club"] is not None for r in nfl_rows)
    ben_brown = next(r for r in nfl_rows if r["player"] == "Ben Brown")
    assert ben_brown["club"] == "NE"
    assert ben_brown["game_day"] == "WEDNESDAY, SEPTEMBER 9TH"
    assert set(ben_brown["matchup"]) == {"NE", "SEA"}
    assert ben_brown["practice"] == "DNP"
    assert ben_brown["game_status"] == "Out"


def test_nfl_com_browns_agree_with_the_club_site(nfl_rows, club_reports):
    """The two official publications of the same report must agree on the
    final practice day and the game status."""
    club = {row["player"]: row for row in club_reports[0].rows}
    league = {r["player"]: r for r in nfl_rows if r["club"] == "CLE"}
    assert set(club) == set(league)
    for player, row in club.items():
        assert league[player]["practice"] == row["practice"][-1][1], player
        assert league[player]["game_status"] == row["game_status"], player


# -- teams ------------------------------------------------------------------

def test_every_club_resolves_by_each_label():
    assert len(CLUBS) == 32
    for club in CLUBS:
        assert abbr_for(club.abbr) == club.abbr
        assert abbr_for(club.name) == club.abbr
        assert abbr_for(club.nickname) == club.abbr
    assert abbr_for("LAR") == "LA"
    assert abbr_for("Nowhere Nobodies") is None
