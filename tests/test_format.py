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


class _Spec:
    kind = "epa"


class _Matchup:
    spec = _Spec()

    def __init__(self, delta, worth):
        self.delta, self.worth = delta, worth


@pytest.mark.parametrize("rank, expected", [
    (1, "t-elite"), (3, "t-elite"), (5, "t-good"), (9, "t-good"),
    (16, "t-mid"), (24, "t-poor"), (30, "t-worst"), (32, "t-worst"),
])
def test_rank_tiers_have_five_steps(rank, expected):
    assert fmt.rank_tier(rank, 32, True) == expected


def test_neutral_and_missing_ranks_are_never_colored():
    assert fmt.rank_tier(1, 32, None) == ""
    assert fmt.rank_tier(None, 32, True) == ""
    assert fmt.rank_tier(1, 3, True) == ""          # too small a field to rank


BANDS = dict(elite=0.995, good=0.97, bad=0.90, worst=0.80)


@pytest.mark.parametrize("value, expected", [
    (1.0, "t-elite"), (0.98, "t-good"), (0.95, "t-mid"),
    (0.88, "t-poor"), (0.70, "t-worst"),
])
def test_level_tiers_use_explicit_thresholds(value, expected):
    assert fmt.level_tier(value, **BANDS) == expected


def test_level_tier_of_a_missing_figure_is_uncolored():
    assert fmt.level_tier(None, **BANDS) == ""


def test_worth_is_colored_in_whatever_units_it_prints():
    assert fmt.worth_tier(_Matchup(-0.05, -1.75)) == "t-poor"
    assert fmt.worth_tier(_Matchup(0.2, 5.0)) == "t-elite"
    assert fmt.worth_tier(_Matchup(None, None)) == ""
    # A rate gap is banded in percentage points, not converted to points.
    rate = _Matchup(0.072, None)
    rate.spec = type("S", (), {"kind": "pct"})()
    assert fmt.worth_tier(rate) == "t-good"


def test_grid_class():
    assert fmt.grid_class(0.5, 0) == "g-empty"
    assert fmt.grid_class(0.9, 4) == "g-low"
    assert fmt.grid_class(0.3, 10) == "g-pos"
    assert fmt.grid_class(-0.3, 10) == "g-neg"
    assert fmt.grid_class(0.1, 10) == "g-mid"


def test_an_allowed_grid_is_shaded_from_the_defenses_side():
    """EPA allowed is the defense being beaten, so a high number is its worst
    cell, not its best. Shading it like an offense read the grid backwards."""
    assert fmt.grid_class(0.3, 10, good_when_high=False) == "g-neg"
    assert fmt.grid_class(-0.3, 10, good_when_high=False) == "g-pos"
    # Too few plays to say anything either way.
    assert fmt.grid_class(0.3, 2, good_when_high=False) == "g-low"


def test_lane_class_uses_the_narrower_run_band():
    assert fmt.lane_class(0.12, 10) == "g-pos"
    assert fmt.lane_class(-0.12, 10) == "g-neg"
    assert fmt.lane_class(0.04, 10) == "g-mid"
    assert fmt.lane_class(0.12, 2) == "g-low"
    assert fmt.lane_class(0.12, 0) == "g-empty"
    assert fmt.lane_class(0.12, 10, good_when_high=False) == "g-neg"


def test_worth_reads_in_points_per_game_or_rate_points():
    assert fmt.worth(_Matchup(-0.05, -1.75)) == "−1.8 pts/game"
    rate = _Matchup(0.072, None)
    rate.spec = type("S", (), {"kind": "pct"})()
    # A no-break space inside the unit: on a phone the cell wraps between the
    # figure and "pct pts", never through it.
    assert fmt.worth(rate) == "+7.2 pct pts"
    assert fmt.worth(_Matchup(None, None)) == "–"


def test_kickoff_in_eastern():
    text = fmt.kickoff_et(datetime(2026, 9, 20, 17, tzinfo=timezone.utc))
    assert text == "Sun Sep 20 · 1:00 PM ET"


def test_sparkline_skips_missing_points_and_draws_zero():
    svg = str(fmt.sparkline([0.1, math.nan, -0.2, 0.05]))
    assert svg.startswith("<svg") and "polyline" in svg and 'stroke-dasharray' in svg
    assert fmt.sparkline([0.1]) == ""
