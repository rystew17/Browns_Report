"""Opponent-adjusted ratings: as-of, and actually adjusted for the opponent."""

from __future__ import annotations

import numpy as np
import pandas as pd

from browns_report.projections import adjusted, team_games


def _games(rows):
    frame = pd.DataFrame(rows, columns=["season", "week", "home_team", "away_team",
                                        "home_score", "away_score"])
    frame["game_id"] = [f"g{i}" for i in range(len(frame))]
    frame["result"] = frame.home_score - frame.away_score
    frame["finished"] = True
    frame["neutral"] = False
    return frame


def _round_robin(seasons=(2020, 2021, 2022), teams=8, strength=None, seed=2):
    rng = np.random.default_rng(seed)
    names = [f"T{i}" for i in range(teams)]
    strength = strength or {name: 0.0 for name in names}
    rows = []
    for season in seasons:
        for week in range(1, 15):
            order = rng.permutation(names)
            for home, away in zip(order[::2], order[1::2]):
                margin = strength[home] - strength[away] + 2.0 + rng.normal(0, 10)
                points = 20 + rng.normal(0, 3)
                rows.append((season, week, home, away,
                             round(points + margin / 2), round(points - margin / 2)))
    return _games(rows)


def test_ratings_see_only_the_weeks_before_the_one_they_are_used_in():
    games = _round_robin()
    first = adjusted.margin_ratings(games)
    changed = games.copy()
    pivot = 100
    changed.loc[pivot:, ["home_score", "result"]] = [99, 99]
    second = adjusted.margin_ratings(changed)
    # every game in the same week as the pivot shares its fit, so compare before it
    week = changed.loc[pivot, ["season", "week"]].to_list()
    same_week = (changed["season"] == week[0]) & (changed["week"] == week[1])
    before = np.arange(len(games)) < np.flatnonzero(same_week)[0]
    assert np.allclose(first.edge[before], second.edge[before])
    assert not np.allclose(first.edge[~before], second.edge[~before])


def test_a_strong_team_rates_above_a_weak_one_and_home_field_comes_out():
    strength = {f"T{i}": value for i, value in enumerate([10, 6, 3, 0, 0, -3, -6, -10])}
    games = _round_robin(strength=strength)
    ratings = adjusted.margin_ratings(games)
    last = games[(games["season"] == 2022) & (games["week"] == 14)]
    rated = {}
    for i in last.index:
        rated[games.loc[i, "home_team"]] = ratings.home[i]
        rated[games.loc[i, "away_team"]] = ratings.away[i]
    assert rated["T0"] > rated["T3"] > rated["T7"]
    assert 0.5 < ratings.field[last.index[0]] < 4.0


def test_a_rating_is_not_fitted_until_enough_games_sit_behind_it():
    """Sixty-four finished games, about a quarter of an NFL season, before any
    rating is used: a fit on fewer is a list of schedules, not of teams."""
    games = _round_robin(seasons=(2020, 2021))
    ratings = adjusted.margin_ratings(games)
    assert ratings.edge[0] == 0.0          # week 1 of the first season: nothing to fit on
    assert (ratings.edge[:64] == 0.0).all()
    assert ratings.edge[-1] != 0.0


def test_an_offense_that_only_played_good_defenses_is_adjusted_upward():
    games = _round_robin(seasons=(2020, 2021))
    rows = []
    rng = np.random.default_rng(5)
    for g in games.itertuples():
        for team, opponent in ((g.home_team, g.away_team), (g.away_team, g.home_team)):
            # T0 faces only the league's best defense in the fixture below.
            base = 0.10 if team == "T0" else 0.0
            stingy = -0.25 if opponent == "T1" else 0.0
            rows.append(dict(game_id=g.game_id, season=g.season, team=team, opponent=opponent,
                             off_epa=base + stingy + rng.normal(0, 0.05)))
    per_play = pd.DataFrame(rows)
    # A light penalty: this fixture is eight teams, where production has 32
    # and ten times the rows behind each rating.
    ratings = adjusted.epa_ratings(games, per_play, adjusted.AdjustedParams(penalty=2.0))
    last = games.index[-1]
    offense = {games.loc[i, "home_team"]: ratings["offense"].home[i] for i in games.index[-4:]}
    offense.update({games.loc[i, "away_team"]: ratings["offense"].away[i] for i in games.index[-4:]})
    defense = {games.loc[i, "home_team"]: ratings["defense"].home[i] for i in games.index[-4:]}
    defense.update({games.loc[i, "away_team"]: ratings["defense"].away[i] for i in games.index[-4:]})
    assert defense["T1"] < -0.1                      # the good defense is rated as one
    assert offense["T0"] > 0.05                      # and the offense it held is credited back
    assert np.isfinite(adjusted.epa_edge(ratings)[last])


def test_team_game_rows_read_both_sides_from_the_same_plays():
    pbp = pd.DataFrame([
        dict(game_id="g", season=2024, season_type="REG", posteam="A", defteam="B",
             epa=1.0, play_type="pass", qb_dropback=1.0),
        dict(game_id="g", season=2024, season_type="REG", posteam="A", defteam="B",
             epa=-0.5, play_type="run", qb_dropback=0.0),
        dict(game_id="g", season=2024, season_type="REG", posteam="B", defteam="A",
             epa=0.2, play_type="run", qb_dropback=0.0),
        dict(game_id="g", season=2024, season_type="PRE", posteam="A", defteam="B",
             epa=9.0, play_type="pass", qb_dropback=1.0),
    ])
    rows = team_games.team_games(pbp).set_index("team")
    assert rows.loc["A", "plays"] == 2 and rows.loc["A", "epa"] == 0.5
    assert rows.loc["A", "dropback_epa"] == 1.0 and rows.loc["A", "rush_epa"] == -0.5
    assert rows.loc["A", "epa_allowed"] == 0.2 and rows.loc["B", "epa_allowed"] == 0.5
    rates = team_games.per_play(rows.reset_index()).set_index("team")
    assert rates.loc["A", "off_epa"] == 0.25 and rates.loc["B", "def_epa"] == 0.25
