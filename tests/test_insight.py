"""The written notes: what gets said, and that it is said the same way twice.

No sentence here is generated. These tests pin the two properties that make
that claim checkable -- the same game produces the same words, and a figure
in a sentence is a figure on the page.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from browns_report.insight import findings, notes, voice
from browns_report.metrics import matchups as mu
from browns_report.report import view


# ---------------------------------------------------------------------------
# Voice
# ---------------------------------------------------------------------------


def test_every_band_offers_a_phrasing():
    for table in (voice.RANK_BANDS, voice.EDGE_BANDS, voice.PLAYER_BANDS):
        for _, name, phrasings in table:
            assert phrasings, name


def test_a_subject_is_worded_the_same_way_every_time():
    first = voice.describe_rank(2, subject="CLE", aspect="epa_per_play")
    assert first
    for _ in range(25):
        assert voice.describe_rank(2, subject="CLE", aspect="epa_per_play") == first


def test_the_wording_survives_a_new_process():
    """Python salts `str.__hash__` per process, so a hash-based picker words
    the same report differently on every run. The picker uses zlib.crc32.
    """
    code = ("from browns_report.insight import voice;"
            "print(voice.describe_rank(2, subject='CLE', aspect='epa_per_play'))")
    seen = {subprocess.run([sys.executable, "-c", code], capture_output=True,
                           text=True, check=True).stdout.strip()
            for _ in range(2)}
    assert len(seen) == 1, seen


def test_a_neighbours_wording_is_stepped_over_not_repeated():
    taken = voice.describe_rank(2, subject="CLE", aspect="epa_per_play")
    other = voice.describe_rank(2, subject="CLE", aspect="epa_per_play", avoid=[taken])
    assert other and other != taken
    # Both still mean the same thing: they come from one band.
    assert {taken, other} <= set(voice.band_for_rank(2)[1])


def test_bands_follow_the_rank():
    assert voice.band_for_rank(1)[0] == "elite"
    assert voice.band_for_rank(16)[0] == "middling"
    assert voice.band_for_rank(32)[0] == "worst"
    assert voice.band_for_rank(None) is None


# ---------------------------------------------------------------------------
# Findings
# ---------------------------------------------------------------------------


def _row(metric: str, label: str, team: str, value: float, rank: int, teams: int = 32):
    row = view.Row(label=label, glossary=metric, kind="epa", source="offense",
                   metric=metric, direction=True)
    row.cells[("blend", team)] = view.Cell(value, rank, teams)
    return row


def test_only_figures_near_an_end_of_the_league_become_findings():
    rows = [_row("a", "Metric A", "CLE", 0.2, 1),      # top of the league
            _row("b", "Metric B", "CLE", 0.0, 16),     # unremarkable
            _row("c", "Metric C", "CLE", -0.3, 31)]    # bottom of the league
    found = findings.team_findings(rows, "CLE")
    assert {f.aspect for f in found} == {"a", "c"}


def test_a_subject_is_held_to_its_budget_and_keeps_the_most_remarkable():
    rows = [_row("a", "A", "CLE", 0.1, 5), _row("b", "B", "CLE", 0.1, 3),
            _row("c", "C", "CLE", 0.1, 32), _row("d", "D", "CLE", 0.1, 30)]
    found = findings.team_findings(rows, "CLE")
    assert len(found) == findings.BUDGET["team"]
    # Distance from the middle decides. 5th is the nearest to average here, so
    # it is the one dropped; 3rd and 30th are equidistant and break on name.
    assert [f.aspect for f in found] == ["c", "b", "d"]


def test_leading_the_league_and_trailing_it_are_equally_worth_saying():
    """Distance is measured from the middle, so it is symmetric: a team's best
    figure and its worst compete for the same budget on equal terms."""
    best = findings.team_findings([_row("a", "A", "CLE", 0.1, 1)], "CLE")[0]
    worst = findings.team_findings([_row("a", "A", "CLE", 0.1, 32)], "CLE")[0]
    assert best.distance == pytest.approx(worst.distance)
    assert best.flattering and not worst.flattering


def test_findings_are_ordered_independently_of_input_order():
    rows = [_row("a", "A", "CLE", 0.1, 1), _row("b", "B", "CLE", 0.1, 32)]
    assert ([f.aspect for f in findings.team_findings(rows, "CLE")]
            == [f.aspect for f in findings.team_findings(rows[::-1], "CLE")])


def test_a_figure_with_no_rank_is_never_a_finding():
    row = view.Row(label="A", glossary="a", kind="epa", source="offense",
                   metric="a", direction=True)
    row.cells[("blend", "CLE")] = view.Cell(0.5, None, 32)
    assert findings.team_findings([row], "CLE") == []


def _matchup(key: str, worth: float, edge: str = "offense"):
    spec = mu.MatchupSpec(key, key.title(), "team", f"{key}_metric",
                          f"{key} label", "epa", 0.05)
    return mu.Matchup(spec=spec, window="blend",
                      offense=mu.Side("CLE", 0.1, 4, 1), defense=mu.Side("TB", 0.0, 28, 1),
                      league=0.0, teams=32, expectation=0.1, delta=0.1,
                      edge=edge, worth=worth)


def test_only_matchups_with_a_called_edge_are_findings():
    called = _matchup("pass", 4.0)
    even = _matchup("run", 0.1, edge="even")
    found = findings.unit_findings([called, even])
    assert [f.aspect for f in found] == ["pass"]


def test_the_widest_matchup_leads():
    found = findings.unit_findings([_matchup("run", 1.5), _matchup("pass", 6.0)])
    assert [f.aspect for f in found] == ["pass", "run"]


# ---------------------------------------------------------------------------
# Notes
# ---------------------------------------------------------------------------


def test_a_team_sentence_carries_the_figure_and_the_rank_it_describes():
    found = findings.team_findings([_row("a", "EPA per play", "CLE", -0.25, 31)], "CLE")
    sentence = notes.team_sentence(found[0], avoid=[])
    assert "CLE" in sentence and "31st" in sentence and "−0.250" in sentence
    assert sentence.endswith(".")


def test_a_unit_sentence_names_both_sides_and_what_the_gap_is_worth():
    found = findings.unit_findings([_matchup("pass", 4.0)])
    sentence = notes.unit_sentence(found[0], avoid=[])
    assert "CLE" in sentence and "TB" in sentence
    assert "4th" in sentence and "28th" in sentence
    assert "pts/game" in sentence


def test_the_same_findings_produce_the_same_sentences():
    built = [findings.unit_findings([_matchup("pass", 4.0), _matchup("run", 2.0)])
             for _ in range(3)]
    rendered = {tuple(notes.unit_notes(f)) for f in built}
    assert len(rendered) == 1


def test_two_notes_in_a_row_do_not_reuse_one_phrasing():
    found = findings.unit_findings([_matchup("pass", 4.0), _matchup("run", 3.5)])
    first, second = notes.unit_notes(found)
    assert first != second


def test_an_acronym_label_is_not_lower_cased_mid_sentence():
    """"EPA per target" must not become "epa per target", nor CPOE cpoe."""
    assert notes._phrase("EPA per target") == "EPA per target"
    assert notes._phrase("CPOE") == "CPOE"
    assert notes._phrase("Point differential per game") == "point differential per game"
    assert notes._phrase("Yards per carry") == "yards per carry"


def test_what_a_gap_is_worth_is_unsigned_once_the_holder_is_named():
    """`fmt.worth` signs toward the offense, so a defense's edge prints
    negative -- "a mismatch for the TB defense, worth -7.5 pts/game" reads as
    though the edge cost them. The sentence names the holder instead."""
    defensive_edge = _matchup("pass", -7.5, edge="defense")
    assert notes._worth_unsigned(defensive_edge) == "7.5 pts/game"
    sentence = notes.unit_sentence(findings.unit_findings([defensive_edge])[0], avoid=[])
    assert "worth 7.5 pts/game" in sentence
    assert "−7.5" not in sentence
