"""The mechanics of the written notes. Each case here was a bug on the page."""

from __future__ import annotations

import math

import pytest

from browns_report.insight import grammar as g
from browns_report.metrics.units_map import UNIT_LABELS


@pytest.mark.parametrize("count, text", [
    (0, "zero"), (1, "one"), (9, "nine"), (10, "ten"),
    (11, "11"), (137, "137"), (1234, "1,234"),
])
def test_small_counts_read_as_words_and_large_ones_as_digits(count, text):
    assert g.number_word(count) == text


@pytest.mark.parametrize("number, text", [
    (1, "1st"), (2, "2nd"), (3, "3rd"), (4, "4th"), (11, "11th"), (12, "12th"),
    (13, "13th"), (21, "21st"), (94, "94th"), (103, "103rd"),
])
def test_ordinals(number, text):
    """"3 percentile" reached the page; it must read "3rd percentile"."""
    assert g.ordinal(number) == text


@pytest.mark.parametrize("count, text", [
    (1, "one game"), (2, "two games"), (0, "zero games"), (23, "23 games"),
])
def test_counted_nouns_agree(count, text):
    assert g.count_of(count, "game") == text


def test_an_irregular_plural_is_given_not_guessed():
    assert g.count_of(2, "safety", "safeties") == "two safeties"


@pytest.mark.parametrize("word, expected", [
    ("edge", "an"), ("mismatch", "a"), ("hour", "an"), ("honest gap", "an"),
    ("one-score game", "a"), ("united front", "a"), ("unit", "a"),
    ("EPA edge", "an"), ("TD", "a"), ("NFL defense", "an"), ("RB", "an"),
    ("elite unit", "an"), ("glaring weakness", "a"),
])
def test_the_article_follows_the_sound_not_the_spelling(word, expected):
    assert g.article(word) == expected


@pytest.mark.parametrize("items, text", [
    ([], ""),
    (["A"], "A"),
    (["A", "B"], "A and B"),
    (["A", "B", "C"], "A, B and C"),
])
def test_lists_join_without_a_comma_before_a_two_item_and(items, text):
    assert g.oxford(items) == text


def test_a_long_list_says_how_many_it_left_out():
    """`names[:2]` told the reader two players were out when five were."""
    names = ["A", "B", "C", "D", "E"]
    assert g.oxford_capped(names, 2) == "A, B and three others"
    assert g.oxford_capped(["A", "B"], 2) == "A and B"


def test_every_real_unit_label_gets_the_right_verb():
    """"CLE's quarterback are at 89.6%" was on the page."""
    singular = {"Quarterback", "Backfield", "Offensive line", "Defensive line"}
    for label in UNIT_LABELS.values():
        expected = "is" if label in singular else "are"
        assert g.verb(label, "is", "are") == expected, label


def test_possessives():
    assert g.possessive("Delpit") == "Delpit's"
    assert g.possessive("CLE") == "CLE's"
    # A name already ending in s takes the bare apostrophe.
    assert g.possessive("Travis") == "Travis'"


def test_a_sentence_opens_on_a_capital_and_closes_on_a_stop():
    assert g.sentence("cle leads the league") == "Cle leads the league."
    assert g.sentence("already fine.") == "Already fine."
    assert g.sentence("a question?") == "A question?"
    assert g.sentence("  spaced   out  ") == "Spaced out."


def test_an_opening_acronym_survives_capitalisation_both_ways():
    assert g.sentence("EPA per play leads it") == "EPA per play leads it."
    assert g.lower_first("EPA per target") == "EPA per target"
    assert g.lower_first("Yards per carry") == "yards per carry"


@pytest.mark.parametrize("value", [None, math.nan, math.inf])
def test_missing_figures_produce_nothing_rather_than_a_crash(value):
    assert g.number_word(value) == ""
    assert g.ordinal(value) == ""
    assert g.count_of(value, "game") == ""
