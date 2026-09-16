"""The weighted window: mainly this season, supplemented by the last."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from browns_report.metrics import blend
from browns_report.metrics.profile import WindowProfile, WindowSpec, rank_frame


@pytest.mark.parametrize("games, share", [
    (0, 1.0),                  # before a team's first game: all prior season
    (1, 0.30),                 # after one game: 70% this season
    (2, 0.20),
    (3, 0.10),
    (4, 0.0),                  # gone from the fourth game on
    (17, 0.0),
])
def test_prior_share_schedule(games, share):
    assert blend.prior_share(games) == pytest.approx(share)


def test_prior_share_only_ever_shrinks():
    shares = [blend.prior_share(g) for g in range(1, 12)]
    assert all(a >= b for a, b in zip(shares, shares[1:]))


def test_blend_frames_weights_and_falls_back():
    current = pd.DataFrame({"epa_per_play": {"CLE": -0.20, "TB": None, "NYJ": 0.10},
                            "red_zone_td_rate": {"CLE": None, "TB": 0.5, "NYJ": 0.6},
                            "games": {"CLE": 1, "TB": 1, "NYJ": 1}})
    prior = pd.DataFrame({"epa_per_play": {"CLE": -0.10, "TB": 0.05, "NYJ": None},
                          "red_zone_td_rate": {"CLE": 0.55, "TB": 0.7, "NYJ": 0.4}})
    shares = pd.Series({"CLE": 0.3, "TB": 0.3, "NYJ": 0.3})
    out = blend.blend_frames(current, prior, shares)
    # 0.7 * -0.20 + 0.3 * -0.10 = -0.17
    assert out.loc["CLE", "epa_per_play"] == pytest.approx(-0.17)
    # TB has no current EPA: prior stands in. NYJ has no prior: current stands in.
    assert out.loc["TB", "epa_per_play"] == pytest.approx(0.05)
    assert out.loc["NYJ", "epa_per_play"] == pytest.approx(0.10)
    # CLE has no red-zone trips this season: prior stands in.
    assert out.loc["CLE", "red_zone_td_rate"] == pytest.approx(0.55)
    assert out.loc["TB", "red_zone_td_rate"] == pytest.approx(0.7 * 0.5 + 0.3 * 0.7)
    assert out.loc["CLE", "prior_share"] == pytest.approx(0.3)


def test_totals_are_never_blended():
    current = pd.DataFrame({"kick_return_epa_oa": {"CLE": 3.0}, "st_oa_per_game": {"CLE": 3.0}})
    prior = pd.DataFrame({"kick_return_epa_oa": {"CLE": -5.0}, "st_oa_per_game": {"CLE": -0.3}})
    out = blend.blend_frames(current, prior, pd.Series({"CLE": 0.3}))
    assert "kick_return_epa_oa" not in out.columns
    assert out.loc["CLE", "st_oa_per_game"] == pytest.approx(0.7 * 3.0 + 0.3 * -0.3)


def _window(label, offense, games, league):
    off = pd.DataFrame(offense)
    empty = pd.DataFrame()
    w = WindowProfile(spec=WindowSpec(label, 2026 if label == "season" else 2025), games=games,
                      offense=off, defense=off, drives_offense=empty, drives_defense=empty,
                      special_teams=empty, coaching=empty)
    w.league = {"offense": pd.Series(league), "defense": pd.Series(league)}
    w.ranks = {"offense": rank_frame(off, side="offense")}
    return w


def test_each_season_is_shrunk_before_the_seasons_are_weighted():
    # CLE went 0 for 2 in the red zone this season and 30% on 50 trips last.
    season = _window("season", {"red_zone_td_rate": {"CLE": 0.0, "TB": 0.6},
                                "red_zone_trips": {"CLE": 2.0, "TB": 5.0}},
                     {"CLE": ["g1"], "TB": ["g1"]}, {"red_zone_td_rate": 0.55})
    prior = _window("prior", {"red_zone_td_rate": {"CLE": 0.30, "TB": 0.6},
                              "red_zone_trips": {"CLE": 54.0, "TB": 54.0}},
                    {"CLE": list("abcd"), "TB": list("abcd")}, {"red_zone_td_rate": 0.55})
    from browns_report.metrics.shrink import STABILIZERS, weight

    w = blend.blend_window(season, prior)
    k = STABILIZERS["red_zone_td_rate"].k
    current = weight(2, k) * 0.0 + (1 - weight(2, k)) * 0.55
    previous = weight(54, k) * 0.30 + (1 - weight(54, k)) * 0.55
    assert w.offense.loc["CLE", "red_zone_td_rate"] == pytest.approx(
        0.7 * current + 0.3 * previous)
    # Two trips cannot rank a team last, but a team bad in both seasons still
    # reads as bad: below league, not parked on it.
    assert 0.25 < w.offense.loc["CLE", "red_zone_td_rate"] < 0.48


def test_blend_window_uses_each_teams_games_and_ranks_the_result():
    season = _window("season", {"epa_per_play": {"CLE": -0.2, "TB": 0.1}},
                     {"CLE": ["g1"], "TB": ["g2", "g3"]}, {"epa_per_play": 0.0})
    prior = _window("prior", {"epa_per_play": {"CLE": 0.3, "TB": 0.0, "NYJ": 0.2}},
                    {"CLE": list("abc"), "TB": list("abc"), "NYJ": list("abc")},
                    {"epa_per_play": 0.02})
    w = blend.blend_window(season, prior)
    assert w.spec.label == "blend"
    assert w.prior_share["CLE"] == pytest.approx(0.30)
    assert w.prior_share["TB"] == pytest.approx(0.20)
    assert w.prior_share["NYJ"] == pytest.approx(1.0)   # no 2026 games yet
    assert w.offense.loc["CLE", "epa_per_play"] == pytest.approx(0.7 * -0.2 + 0.3 * 0.3)
    assert w.offense.loc["NYJ", "epa_per_play"] == pytest.approx(0.2)
    # League share from the median games played among teams that have played (1.5 -> 1).
    assert w.league_prior_share == pytest.approx(0.30)
    assert w.league["offense"]["epa_per_play"] == pytest.approx(0.7 * 0.0 + 0.3 * 0.02)
    ranks = w.ranks["offense"]["epa_per_play"]
    assert ranks.loc["NYJ"] == 1 and ranks.loc["CLE"] == 3
    # Defense ranks are ordered for a defense: least allowed is best.
    assert w.ranks["defense"]["epa_per_play"].loc["CLE"] == 1
    assert math.isclose(w.offense.loc["CLE", "prior_share"], 0.30)


def test_the_league_baseline_weights_like_the_teams_it_averages():
    """On the Saturday of week 1 two clubs had played once and thirty not at all.
    A median over the two who had played weighted the league 70% toward a
    two-game sample while every team sat at 100% last season, putting the
    red-zone baseline at 45% against teams averaging 55%."""
    week_one = {f"T{i}": 0 for i in range(30)} | {"A": 1, "B": 1}
    assert blend.league_prior_share(week_one) == 1.0
    week_two = {f"T{i}": 1 for i in range(32)}
    assert blend.league_prior_share(week_two) == pytest.approx(blend.PRIOR_SHARE_AFTER_FIRST_GAME)
    assert blend.league_prior_share({}) == 1.0
