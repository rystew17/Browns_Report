from __future__ import annotations

import math
from datetime import datetime, timezone

import pytest
from jinja2 import Undefined

from browns_report.report import format as fmt


@pytest.mark.parametrize("value", [None, math.nan, math.inf, "", "  ", Undefined()])
def test_missing_values_render_as_a_dash(value):
    assert fmt.missing(value)
    for kind in fmt.KINDS:
        assert fmt.value(value, kind) == fmt.EMPTY


def test_zero_is_a_value_not_missing():
    assert not fmt.missing(0)
    assert fmt.pct(0) == "0.0%"
    assert fmt.epa(0) == "0.000"


@pytest.mark.parametrize("value, text", [
    (0.1234, "+0.123"), (-0.2061, "−0.206"), (0.0004, "0.000"), (-0.0004, "0.000"),
])
def test_epa_is_signed_with_a_real_minus(value, text):
    assert fmt.epa(value) == text


def test_other_kinds():
    assert fmt.pct(0.4312) == "43.1%"
    assert fmt.points(2.44) == "+2.4"
    assert fmt.number(3.456, 2) == "3.46"
    assert fmt.integer(1234.4) == "1,234"
    assert fmt.seconds(27.44) == "27.4s"
    assert fmt.value(1812, "clock") == "30:12"
    assert fmt.value(59.6, "clock") == "1:00"


@pytest.mark.parametrize("rank, text", [
    (1, "1st"), (2, "2nd"), (3, "3rd"), (4, "4th"), (11, "11th"), (12, "12th"),
    (13, "13th"), (21, "21st"), (22, "22nd"), (32, "32nd"), (None, "–"),
])
def test_ordinal(rank, text):
    assert fmt.ordinal(rank) == text


def test_rank_tiers_use_quarters_and_skip_neutral_metrics():
    assert fmt.rank_tier(8, 32, True) == "tier-top"
    assert fmt.rank_tier(9, 32, True) == ""
    assert fmt.rank_tier(25, 32, False) == "tier-bottom"
    assert fmt.rank_tier(1, 32, None) == ""
    assert fmt.rank_tier(None, 32, True) == ""


def test_grid_class():
    assert fmt.grid_class(0.5, 0) == "g-empty"
    assert fmt.grid_class(0.9, 4) == "g-low"
    assert fmt.grid_class(0.3, 10) == "g-pos"
    assert fmt.grid_class(-0.3, 10) == "g-neg"
    assert fmt.grid_class(0.1, 10) == "g-mid"


class _Spec:
    kind = "epa"


class _Matchup:
    spec = _Spec()

    def __init__(self, delta, worth):
        self.delta, self.worth = delta, worth


def test_worth_reads_in_points_per_game_or_rate_points():
    assert fmt.worth(_Matchup(-0.05, -1.75)) == "−1.8 pts/game"
    rate = _Matchup(0.072, None)
    rate.spec = type("S", (), {"kind": "pct"})()
    assert fmt.worth(rate) == "+7.2 pct pts"
    assert fmt.worth(_Matchup(None, None)) == "–"


def test_kickoff_in_eastern():
    text = fmt.kickoff_et(datetime(2026, 9, 20, 17, tzinfo=timezone.utc))
    assert text == "Sun Sep 20 · 1:00 PM ET"


def test_sparkline_skips_missing_points_and_draws_zero():
    svg = str(fmt.sparkline([0.1, math.nan, -0.2, 0.05]))
    assert svg.startswith("<svg") and "polyline" in svg and 'stroke-dasharray' in svg
    assert fmt.sparkline([0.1]) == ""
