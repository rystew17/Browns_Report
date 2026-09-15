"""Shrinking rates toward league average by their own sample."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from browns_report.metrics import shrink


@pytest.mark.parametrize("sample, k, expected", [
    (0, 5, 0.0),
    (2, 5, 2 / 7),
    (5, 5, 0.5),
    (45, 5, 0.9),
    (None, 5, 0.0),
    (float("nan"), 5, 0.0),
])
def test_weight(sample, k, expected):
    assert shrink.weight(sample, k) == pytest.approx(expected)


def test_two_red_zone_trips_are_moved_but_not_erased():
    frame = pd.DataFrame({"red_zone_td_rate": {"CLE": 0.0, "TB": 1.0},
                          "red_zone_trips": {"CLE": 2.0, "TB": 2.0}})
    league = pd.Series({"red_zone_td_rate": 0.55})
    out = shrink.shrink_frame(frame, league)
    w = 2 / (2 + shrink.STABILIZERS["red_zone_td_rate"].k)
    assert out.loc["CLE", "red_zone_td_rate"] == pytest.approx(w * 0.0 + (1 - w) * 0.55)
    # Still clearly below league, not parked on it.
    assert out.loc["CLE", "red_zone_td_rate"] < 0.45
    assert out.loc["TB", "red_zone_td_rate"] > 0.65


def test_a_full_season_keeps_almost_all_of_its_own_rate():
    frame = pd.DataFrame({"red_zone_td_rate": {"CLE": 0.30}, "red_zone_trips": {"CLE": 45.0}})
    out = shrink.shrink_frame(frame, pd.Series({"red_zone_td_rate": 0.55}))
    assert out.loc["CLE", "red_zone_td_rate"] == pytest.approx(0.9 * 0.30 + 0.1 * 0.55)


def test_constants_stay_light_enough_to_show_a_real_weakness():
    """One game must keep real weight, or the report hides what happened."""
    assert shrink.weight(2, shrink.STABILIZERS["red_zone_td_rate"].k) >= 0.25
    assert shrink.weight(35, shrink.STABILIZERS["epa_per_dropback"].k) >= 0.4
    assert shrink.weight(1, shrink.STABILIZERS["points_per_game"].k) >= 0.35


def test_no_observation_becomes_the_league_rate():
    frame = pd.DataFrame({"red_zone_td_rate": {"CLE": float("nan")},
                          "red_zone_trips": {"CLE": 0.0}})
    out = shrink.shrink_frame(frame, pd.Series({"red_zone_td_rate": 0.55}))
    assert out.loc["CLE", "red_zone_td_rate"] == pytest.approx(0.55)


def test_metrics_without_a_denominator_or_league_value_are_untouched():
    frame = pd.DataFrame({"red_zone_td_rate": {"CLE": 0.0}, "mystery_rate": {"CLE": 9.0}})
    out = shrink.shrink_frame(frame, pd.Series({"red_zone_td_rate": 0.55, "mystery_rate": 1.0}))
    assert out.loc["CLE", "red_zone_td_rate"] == 0.0     # no red_zone_trips column
    assert out.loc["CLE", "mystery_rate"] == 9.0         # no stabilizer

    frame2 = pd.DataFrame({"red_zone_td_rate": {"CLE": 0.0}, "red_zone_trips": {"CLE": 2.0}})
    assert shrink.shrink_frame(frame2, pd.Series({"other": 1.0})).loc["CLE", "red_zone_td_rate"] == 0.0


def test_every_stabilizer_names_a_real_metric():
    from browns_report.metrics.profile import DIRECTIONS

    unknown = sorted(set(shrink.STABILIZERS) - set(DIRECTIONS))
    assert not unknown, unknown
    assert all(s.k > 0 for s in shrink.STABILIZERS.values())
