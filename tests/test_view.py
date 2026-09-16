"""View-layer decisions about what actually reaches the page."""

from __future__ import annotations

import math

import pytest

from browns_report.report import view


@pytest.mark.parametrize("rank, value, shown", [
    (1, 120, True),           # led the position
    (10, 3, True),            # the last rank still worth printing
    (11, 40, False),          # good production, unremarkable rank
    (None, 9, False),         # never ranked
    (5, None, False),         # no total to rank
    (2, math.nan, False),
])
def test_a_counting_total_earns_a_rank_only_when_it_is_worth_reading(rank, value, shown):
    assert view.counts_as_notable(rank, value) is shown


@pytest.mark.parametrize("rank", [1, 5, 8, 10])
def test_a_zero_total_never_prints_a_rank_however_high_the_tie_lands(rank):
    """One game in, most of the league is tied on zero sacks, and a tie that
    large reaches inside the top ten. "0 sacks, 10th" is noise dressed as a
    leaderboard -- the same complaint as the old "0 tackles, 117th of 188".
    """
    assert view.counts_as_notable(rank, 0) is False
    assert view.counts_as_notable(rank, 0.0) is False


def test_every_definition_a_page_asks_for_exists():
    """A glossary key with no entry renders as nothing at all, which is the
    quietest way for a definition to go missing off a page."""
    glossary = view.glossary()
    missing = {key for keys in view.page_glossary_keys().values()
               for key in keys if key not in glossary}
    assert not missing, f"no glossary entry for: {sorted(missing)}"


def test_every_definition_is_shown_somewhere():
    """An entry no page asks for is one nobody will ever read."""
    shown = {key for keys in view.page_glossary_keys().values() for key in keys}
    assert not (set(view.glossary()) - shown), sorted(set(view.glossary()) - shown)
