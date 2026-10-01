"""The possession simulation: its tables, its anchoring and its reproducibility."""

from __future__ import annotations

import numpy as np
import pytest
import pandas as pd

from browns_report.projections import simulation as sim


def _drives(seed=4, games=300):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(games):
        for k in range(22):
            qtr = 1 + k * 4 // 22
            diff = int(rng.integers(-14, 15))
            late_lead = qtr == 4 and diff >= 9
            points = rng.choice([0, 3, 7, -7], p=[0.62, 0.15, 0.22, 0.01]) if not late_lead else 0
            rows.append(dict(game_id=f"g{g}", season=2020, points=float(points), qtr=qtr,
                             score_differential=diff,
                             dropbacks=float(1 if late_lead else 4), rushes=float(5 if late_lead else 2)))
    return pd.DataFrame(rows)


def test_the_tables_read_what_drives_in_each_state_did():
    tables = sim.Tables.fit(_drives())
    late_lead = sim.state_index(np.array([2]), np.array([10]))[0]
    early = sim.state_index(np.array([0]), np.array([0]))[0]
    # a team up big late scored nothing and ran; smoothing keeps a little of the league mix
    assert (tables.probs[late_lead] @ tables.values) < 0.5 < (tables.probs[early] @ tables.values)
    assert tables.rushes[late_lead] > tables.rushes[early]
    assert np.allclose(tables.probs.sum(axis=1), 1.0) and tables.mean_drives == 22


def test_a_margin_bucket_splits_ties_one_score_and_more():
    assert list(sim.margin_bucket(np.array([-9, -8, -1, 0, 1, 8, 9]))) == [0, 1, 1, 2, 3, 3, 4]


def test_the_simulation_lands_on_the_projection_it_is_anchored_to():
    tables = sim.Tables.fit(_drives())
    game = sim.simulate(tables, 24.0, 20.0, game_id="anchor")
    assert abs(game.total.mean() - 44.0) < 2.0
    assert game.home_points.mean() > game.away_points.mean()


def test_the_same_game_simulates_the_same_way_twice():
    tables = sim.Tables.fit(_drives())
    first = sim.simulate(tables, 24.0, 20.0, game_id="2026_03_CAR_CLE", simulations=500)
    again = sim.simulate(tables, 24.0, 20.0, game_id="2026_03_CAR_CLE", simulations=500)
    assert np.array_equal(first.total, again.total) and first.home_dropbacks == again.home_dropbacks


def test_no_simulated_game_ends_tied_and_every_score_is_whole():
    tables = sim.Tables.fit(_drives())
    game = sim.simulate(tables, 20.0, 20.0, game_id="even", simulations=2000)
    assert (game.margin != 0).all()
    assert np.array_equal(game.total, np.round(game.total))


def test_prices_set_pushes_aside():
    game = sim.GameSimulation(home_points=np.array([20.0, 24.0, 27.0, 30.0]),
                              away_points=np.array([20.0, 20.0, 20.0, 20.0]),
                              home_dropbacks=0, home_rushes=0, away_dropbacks=0, away_rushes=0)
    # totals 40, 44, 47, 50: over 44 is two of the three that did not push
    assert game.over(44.0) == 2 / 3
    assert game.cover(3.5) == 0.75


def test_closing_prices_sit_on_the_projection_and_keep_the_push():
    tables = sim.Tables.fit(_drives())
    prices = sim.closing_prices(tables, game_id="g", projected_margin=3.0, projected_total=44.0,
                                spread_line=3.0, total_line=44.0)
    # recentred on the projection, so a line on it is close to even once pushes are set aside
    assert 0.35 < prices.cover / (1 - prices.push) < 0.65
    assert 0.35 < prices.over / (1 - prices.total_push) < 0.65
    assert prices.push > 0 and prices.total_push > 0
    none = sim.closing_prices(tables, game_id="g", projected_margin=3.0, projected_total=44.0,
                              spread_line=None, total_line=None)
    assert none.cover is None and none.over is None


def test_a_seasons_tables_read_only_the_five_seasons_before_it():
    rows = pd.DataFrame({"season": range(2010, 2027)})
    assert sorted(sim.table_window(rows, 2026)["season"]) == [2021, 2022, 2023, 2024, 2025]


def test_a_reshaped_game_keeps_the_mean_it_was_given():
    values = np.array([0.0, 7.0, 3.0, -3.0, 10.0, -7.0, 14.0, -10.0])
    for scale in (0.5, 1.0, 1.4):
        shaped, weight = sim.reshape(values, 3.0, scale, None)
        assert abs(float(shaped @ weight) - 3.0) <= 0.5      # re-centred, to the whole point
        assert np.array_equal(shaped, np.round(shaped))
    # narrowing really narrows, and widening widens
    narrow, _ = sim.reshape(values, 3.0, 0.5, None)
    wide, _ = sim.reshape(values, 3.0, 1.5, None)
    assert narrow.std() < values.std() < wide.std()


def test_weights_move_mass_onto_a_key_number_without_moving_the_mean():
    values = np.array([0.0, 7.0, 3.0, -3.0, 10.0, -7.0, 14.0, -10.0])
    weights = np.ones(sim.MAX_SHAPED_MARGIN + 1)
    weights[3] = 4.0
    shaped, weight = sim.reshape(values, 3.0, 1.0, weights)
    # the two outcomes that were +3 and -3 now carry four times their share
    assert float(weight[[2, 3]].sum()) == pytest.approx(8 / 14)
    assert len(shaped) == len(values)
    assert abs(float(shaped @ weight) - 3.0) <= 0.5


def test_the_default_shape_prices_exactly_as_before():
    tables = sim.Tables.fit(_drives())
    plain = sim.closing_prices(tables, game_id="g", projected_margin=3.0, projected_total=44.0,
                               spread_line=3.0, total_line=44.0)
    same = sim.closing_prices(tables, game_id="g", projected_margin=3.0, projected_total=44.0,
                              spread_line=3.0, total_line=44.0, shape=sim.Shape())
    assert plain == same and 0 < plain.home_win < 1
