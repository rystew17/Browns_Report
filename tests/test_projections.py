"""The projection engines, on hand-built games.

Each test pins a property the backtests showed matters, or a bug already
caught once: leak-freedom, the 1999 kickoff ordering, the quarterback prior's
off-by-one, a pre-play-by-play starter, the totals continuity correction, and
drivers that sum to the projection.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from browns_report.projections import (backtest, distribution, elo, engine, history, model,
                                       quarterbacks, scoring)
from browns_report.projections import attach as attach_mod


def _games(rows, *, finished=True):
    """A minimal history frame: (season, home, away, home_score, away_score)."""
    frame = pd.DataFrame(rows, columns=["season", "home_team", "away_team", "home_score", "away_score"])
    frame["game_id"] = [f"g{i}" for i in range(len(frame))]
    frame["result"] = frame.home_score - frame.away_score
    frame["total"] = frame.home_score + frame.away_score
    frame["finished"] = finished
    frame["neutral"] = False
    frame["home_qb_id"] = None
    frame["away_qb_id"] = None
    frame["roof"] = "outdoors"
    frame["wind"] = 5.0
    frame["spread_line"] = 0.0
    frame["total_line"] = 44.0
    frame["home_moneyline"] = np.nan
    frame["away_moneyline"] = np.nan
    return frame


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------


def test_a_game_without_a_kickoff_time_is_kept_and_ordered_by_its_date():
    """All 259 games of 1999 lack a kickoff time. The boundary rule dropped
    them, and a missing kickoff sorts last -- so they would have been walked
    after 2026, regressing every rating at the end of history."""
    schedule = pd.DataFrame({
        "game_id": ["1999_01_A_B", "2000_01_A_B"], "season": [1999, 2000],
        "game_type": ["REG", "REG"], "week": [1, 1],
        "gameday": ["1999-09-12", "2000-09-03"], "gametime": [None, "13:00"],
        "home_team": ["B", "B"], "away_team": ["A", "A"],
        "home_score": [20, 17], "away_score": [10, 14], "result": [10, 3], "total": [30, 31],
        "location": ["Home", "Home"],
    })
    games = history.games(schedule, as_of=datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert list(games.game_id) == ["1999_01_A_B", "2000_01_A_B"]
    assert games.finished.all()


def test_a_score_after_the_cutoff_is_withheld_from_the_walk():
    """A rebuilt report must not see results that were not final at its cutoff."""
    schedule = pd.DataFrame({
        "game_id": ["early", "late"], "season": [2026, 2026], "game_type": ["REG", "REG"],
        "week": [1, 2], "gameday": ["2026-09-13", "2026-09-20"], "gametime": ["13:00", "13:00"],
        "home_team": ["B", "B"], "away_team": ["A", "A"],
        "home_score": [20, 30], "away_score": [10, 0], "result": [10, 30], "total": [30, 30],
        "location": ["Home", "Home"],
    })
    games = history.games(schedule, as_of=datetime(2026, 9, 16, tzinfo=timezone.utc))
    late = games.set_index("game_id").loc["late"]
    assert not late.finished and np.isnan(late.result)


def test_a_rebuild_cannot_read_the_weather_or_roof_recorded_after_kickoff():
    """A live build has a forecast and an undecided roof; the schedule fills in
    the measured wind and the roof's position after the game. A rebuild as of
    before kickoff must see what the live build saw."""
    schedule = pd.DataFrame({
        "game_id": ["early", "late"], "season": [2026, 2026], "game_type": ["REG", "REG"],
        "week": [1, 2], "gameday": ["2026-09-13", "2026-09-20"], "gametime": ["13:00", "13:00"],
        "home_team": ["B", "B"], "away_team": ["A", "A"],
        "home_score": [20, 30], "away_score": [10, 0], "result": [10, 30], "total": [30, 30],
        "location": ["Home", "Home"], "roof": ["closed", "closed"],
        "wind": [np.nan, 14.0], "temp": [np.nan, 61.0],
    })
    games = history.games(schedule, as_of=datetime(2026, 9, 16, tzinfo=timezone.utc)).set_index("game_id")
    assert np.isnan(games.loc["late", "wind"]) and np.isnan(games.loc["late", "temp"])
    assert games.loc["late", "roof"] == "" and games.loc["early", "roof"] == "closed"


def test_an_undecided_roof_counts_as_closed_as_often_as_that_stadium_closes_it():
    games = _games([(2020, "A", "B", 20, 17)] * 5)
    games["stadium_id"] = ["S", "S", "S", "S", "S"]
    games["roof"] = ["closed", "closed", "closed", "open", ""]
    games.loc[4, "finished"] = False
    share = model.indoor_share(games)
    assert list(share[:4]) == [1.0, 1.0, 1.0, 0.0] and share[4] == 0.75
    # and only the open share of the wind is felt
    frame = model.features(games, pd.DataFrame(columns=["game_id", "season", "posteam",
                                                         "passer_player_id", "dropbacks", "qb_epa"]))
    assert frame.loc[4, "wind"] == pytest.approx(0.25 * 5.0)


def test_a_stadium_never_seen_open_or_closed_leans_on_the_league():
    games = _games([(2020, "A", "B", 20, 17)] * 3)
    games["stadium_id"] = ["S", "S", "NEW"]
    games["roof"] = ["closed", "open", ""]
    games.loc[2, "finished"] = False
    assert model.indoor_share(games)[2] == 0.5


@pytest.mark.parametrize("text, mph", [("9 mph", 9.0), ("5 to 10 mph", 7.5), (None, None), ("", None)])
def test_the_forecast_wind_is_read_as_published(text, mph):
    assert attach_mod.forecast_wind({"wind_speed": text}) == mph


def test_the_projected_game_takes_the_forecast_wind_and_no_other_game_does():
    games = _games([(2020, "A", "B", 20, 17), (2020, "A", "B", 20, 17)])
    games.loc[1, ["finished", "wind"]] = [False, np.nan]
    served = attach_mod.with_forecast(games, "g1", {"wind_speed": "18 mph"})
    assert served.loc[1, "wind"] == 18.0 and served.loc[0, "wind"] == 5.0
    assert np.isnan(games.loc[1, "wind"])       # the history itself is untouched
    assert attach_mod.with_forecast(games, "g1", None) is games


# ---------------------------------------------------------------------------
# Elo
# ---------------------------------------------------------------------------


def test_elo_never_sees_a_game_before_it_is_played():
    """Changing a later result must not move any earlier pre-game figure."""
    rows = [(2020, "A", "B", 30, 10), (2020, "B", "C", 21, 20), (2020, "C", "A", 7, 35)]
    first = elo.walk(_games(rows))
    changed = rows[:2] + [(2020, "C", "A", 50, 0)]
    second = elo.walk(_games(changed))
    assert np.allclose(first.edge[:3], second.edge[:3])
    assert first.ratings != second.ratings


def test_elo_ratings_stay_zero_sum_and_regress_between_seasons():
    params = elo.EloParams(k=0.1, carry=0.5, cap=21, hfa_default=0.0)
    walk = elo.walk(_games([(2020, "A", "B", 24, 10), (2021, "A", "B", 10, 10)]), params)
    # Each game moves the two teams by equal and opposite amounts.
    assert sum(walk.ratings.values()) == pytest.approx(0.0)
    # 2020 left A at +1.4; 2021 opens at half of it.
    assert walk.edge[1] == pytest.approx(2 * 1.4 * 0.5)


def test_a_blowout_counts_only_up_to_the_cap():
    params = elo.EloParams(k=0.1, carry=1.0, cap=21, hfa_default=0.0)
    capped = elo.walk(_games([(2020, "A", "B", 60, 0), (2020, "A", "B", 0, 0)]), params)
    at_cap = elo.walk(_games([(2020, "A", "B", 21, 0), (2020, "A", "B", 0, 0)]), params)
    assert capped.edge[1] == pytest.approx(at_cap.edge[1])


def test_home_field_falls_back_until_there_are_enough_seasons_to_estimate_it():
    walk = elo.walk(_games([(2020, "A", "B", 10, 0)]), elo.EloParams(hfa_default=2.5))
    assert walk.home_field[0] == pytest.approx(2.5)


# ---------------------------------------------------------------------------
# Quarterbacks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prior_starts, value", [
    (0, -0.170),   # a career first start
    (1, -0.121), (2, -0.121),              # 2nd-3rd
    (3, -0.086), (7, -0.086),              # 4th-8th
    (8, -0.068), (15, -0.068),             # 9th-16th
    (16, 0.010), (39, 0.010),              # 17th-40th
    (40, 0.044), (200, 0.044),             # 41st on
])
def test_the_experience_prior_counts_starts_made_before_the_game(prior_starts, value):
    """The buckets were measured by career start number; the walk counts prior
    starts. Transcribing them was off by one once."""
    assert quarterbacks.experience_prior(prior_starts) == pytest.approx(value)


def test_a_starter_nobody_has_seen_starts_from_the_debut_prior():
    games = _games([(2020, "A", "B", 20, 17)])
    games["home_qb_id"], games["away_qb_id"] = "newbie", "newbie2"
    walk = quarterbacks.walk(games, pd.DataFrame(columns=["game_id", "season", "posteam",
                                                          "passer_player_id", "dropbacks", "qb_epa"]))
    assert walk.home_rating[0] == pytest.approx(-0.170)


def test_a_week_with_no_listed_starter_assumes_last_weeks():
    games = _games([(2020, "A", "B", 20, 17), (2020, "A", "B", 20, 17)])
    games.loc[0, ["home_qb_id", "away_qb_id"]] = ["qa", "qb"]
    games.loc[1, "finished"] = False
    walk = quarterbacks.walk(games, pd.DataFrame(columns=["game_id", "season", "posteam",
                                                          "passer_player_id", "dropbacks", "qb_epa"]))
    assert walk.home_starter[1] == "qa" and walk.away_starter[1] == "qb"


def test_a_starter_from_before_play_by_play_does_not_crash_the_offseason():
    """He has starts but no evidence, and decaying evidence he never had raised
    a KeyError on the first production run."""
    games = _games([(2008, "A", "B", 20, 17), (2009, "A", "B", 20, 17)])
    games["home_qb_id"], games["away_qb_id"] = "veteran", "other"
    walk = quarterbacks.walk(games, pd.DataFrame(columns=["game_id", "season", "posteam",
                                                          "passer_player_id", "dropbacks", "qb_epa"]))
    assert np.isfinite(walk.home_rating).all()


def test_a_better_starter_than_usual_moves_the_adjustment_his_way():
    passers = pd.DataFrame({
        "game_id": ["g0", "g1"], "season": [2020, 2020], "posteam": ["A", "A"],
        "passer_player_id": ["star", "star"], "dropbacks": [40, 40], "qb_epa": [12.0, 12.0]})
    games = _games([(2020, "A", "B", 20, 17), (2020, "A", "B", 20, 17), (2020, "A", "B", 20, 17)])
    games["home_qb_id"] = ["backup", "backup", "star"]
    games["away_qb_id"] = "opp"
    walk = quarterbacks.walk(games, passers)
    # A's usual is the backup; the star starting in game 2 is an upgrade.
    assert walk.adjustment[2] > 0


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def test_scoring_ratings_start_at_the_league_default_and_learn_from_results():
    walk = scoring.walk(_games([(2020, "A", "B", 40, 30), (2020, "A", "B", 40, 30)]),
                        scoring.ScoringParams(rate=0.1, league_default=21.0))
    assert walk.expected_total[0] == pytest.approx(42.0)
    assert walk.expected_total[1] > 42.0


# ---------------------------------------------------------------------------
# Distribution
# ---------------------------------------------------------------------------


def test_every_margin_distribution_sums_to_one():
    dist = distribution.MarginDistribution(sd=13.0)
    assert np.allclose(dist.pmf([-7.0, 0.0, 3.5]).sum(axis=1), 1.0)


def test_an_even_game_is_a_coin_flip():
    dist = distribution.MarginDistribution(sd=13.0)
    assert dist.win_probability(0.0)[0] == pytest.approx(0.5)


def test_fitted_weights_find_a_planted_key_number():
    """A result that lands on 3 far more than a smooth curve allows must come
    back with a weight well above one at 3."""
    rng = np.random.default_rng(7)
    mu = rng.normal(0, 4, 3000)
    results = np.round(mu + rng.normal(0, 13, 3000))
    results[:600] = np.sign(results[:600] + 0.1) * 3
    weights = distribution.fit_weights(mu, results, sd=13.0)
    assert weights[3] > 2.0 and weights[3] > weights[4] * 2


def test_cover_push_and_the_rest_account_for_every_outcome():
    dist = distribution.MarginDistribution(sd=13.0)
    covers, pushes = dist.cover(2.0, 3.0)
    below = dist.pmf(2.0)[0][distribution.MARGINS < 3].sum()
    assert covers[0] + pushes[0] + below == pytest.approx(1.0)
    # A half-point line cannot push.
    assert dist.cover(2.0, 3.5)[1][0] == pytest.approx(0.0)


def test_over_44_and_over_44_and_a_half_both_mean_45_or_more():
    """`line + 0.5` read 44.5 as 45 or more *and a half*; totals are whole numbers."""
    totals = distribution.TotalDistribution(sd=13.0)
    assert totals.over(44.0, 44.5)[0] == pytest.approx(totals.over(44.0, 44.0)[0])


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def test_spread_drivers_sum_to_the_projection_and_an_even_game_is_zero():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 4))
    y = X @ np.array([1.0, 2.0, -1.0, 0.5]) + rng.normal(0, 1, 400)
    fit = model.fit_ridge(X, y, model.SPREAD_FEATURES, alpha=1.0, intercept=False)
    x = np.array([0.3, -1.2, 0.8, 2.0])
    assert sum(fit.contributions(x).values()) == pytest.approx(float(fit.predict(x)[0]))
    assert float(fit.predict(np.zeros(4))[0]) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Backtest and engine
# ---------------------------------------------------------------------------


def test_no_result_reaches_its_own_projection_or_any_earlier_one():
    """In-season figures legitimately use games already played that season, so
    the property is narrower than "a season never sees itself": changing a
    game's result must leave its own projection, and every earlier one,
    exactly as it was. Only games after it may move."""
    rng = np.random.default_rng(3)
    teams = [f"T{i}" for i in range(8)]
    rows = []
    for season in range(2010, 2014):
        for week in range(90):
            h, a = rng.choice(teams, 2, replace=False)
            rows.append((season, h, a, int(rng.integers(0, 40)), int(rng.integers(0, 40))))
    games = _games(rows)
    passers = pd.DataFrame(columns=["game_id", "season", "posteam", "passer_player_id",
                                    "dropbacks", "qb_epa"])
    _, first = backtest.run(games, model.features(games, passers), first_test=2013, last_test=2013)
    pivot = int(np.flatnonzero((games.season == 2013).to_numpy())[40])
    changed = games.copy()
    changed.loc[pivot, ["home_score", "away_score"]] = [70, 0]
    changed.loc[pivot, "result"] = 70
    changed.loc[pivot, "total"] = 70
    _, second = backtest.run(changed, model.features(changed, passers), first_test=2013, last_test=2013)
    upto = np.arange(len(games)) <= pivot
    scored = np.isfinite(first.projected_margin.to_numpy())
    assert np.allclose(first.projected_margin[upto & scored], second.projected_margin[upto & scored])
    # and the change does reach the games after it, or this test proves nothing
    later = ~upto & scored
    assert not np.allclose(first.projected_margin[later], second.projected_margin[later])


def _season_with_passers(seed=5):
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(6)]
    rows = []
    for season in (2020, 2021):
        for _ in range(60):
            h, a = rng.choice(teams, 2, replace=False)
            rows.append((season, h, a, int(rng.integers(0, 40)), int(rng.integers(0, 40))))
    games = _games(rows)
    games["home_qb_id"] = "qb_" + games["home_team"]
    games["away_qb_id"] = "qb_" + games["away_team"]
    passers = pd.DataFrame([
        {"game_id": g.game_id, "season": g.season, "posteam": team,
         "passer_player_id": f"qb_{team}", "dropbacks": 35,
         "qb_epa": float(rng.normal(0, 8))}
        for g in games.itertuples() for team in (g.home_team, g.away_team)])
    return games, passers


def test_no_later_game_moves_an_earlier_feature():
    """The test the Guardians handoff asks for: two histories identical through
    one game and different only after it, and every feature through that game
    must come out exactly the same.

    The quarterback walk measured every passer against his *whole season's*
    league average, so a week-3 rating read weeks 4 to 18 -- in every backtest
    and every training row -- while a live build could only read the weeks
    played. The score-only leak test above could not see it: it passes no
    passers, so the quarterback walk never ran.
    """
    games, passers = _season_with_passers()
    pivot = int(np.flatnonzero((games.season == 2021).to_numpy())[20])
    later = set(games.loc[pivot + 1:, "game_id"])
    changed = passers.copy()
    changed.loc[changed["game_id"].isin(later), "qb_epa"] += 25.0
    first = model.features(games, passers)
    second = model.features(games, changed)
    numeric = [c for c in first.columns if first[c].dtype.kind == "f"]
    upto = slice(0, pivot)
    pd.testing.assert_frame_equal(first.loc[upto, numeric], second.loc[upto, numeric])
    # and the change does reach the games after it, or this proves nothing
    assert not np.allclose(first.loc[pivot + 2:, "qb_combined"], second.loc[pivot + 2:, "qb_combined"])


def test_the_disagreement_record_reads_the_band_the_gap_falls_in():
    held_out = pd.DataFrame({
        "projected_margin": [5.0] * 40 + [0.5] * 40,
        "spread_line": [0.0] * 80,
        "result": [7.0] * 20 + [-7.0] * 20 + [1.0] * 40,
    })
    record = engine.disagreement_record(held_out, gap=5.2)
    assert (record.low, record.high) == (4.5, 6.0)
    assert record.games == 40 and record.model_side_rate == pytest.approx(0.5)
    assert engine.disagreement_record(held_out, gap=8.0) is None     # too few games in that band


def test_a_backtest_with_too_little_history_says_why():
    games = _games([(2012, "A", "B", 20, 17)])
    passers = pd.DataFrame(columns=["game_id", "season", "posteam", "passer_player_id",
                                    "dropbacks", "qb_epa"])
    with pytest.raises(ValueError, match="finished games"):
        backtest.run(games, model.features(games, passers), first_test=2012, last_test=2012)


def test_the_weeks_slate_matches_each_games_own_projection():
    """The closing-line ledger logs the whole week from one fit. For that to be
    the model's number, it has to be exactly what projecting the game alone
    gives."""
    rng = np.random.default_rng(5)
    teams = [f"T{i}" for i in range(8)]
    rows = []
    for season in range(2010, 2014):
        for week in range(150):
            h, a = rng.choice(teams, 2, replace=False)
            rows.append((season, h, a, int(rng.integers(0, 40)), int(rng.integers(0, 40))))
    games = _games(rows)
    games["week"] = np.arange(len(games)) // 4 % 23 + 1
    games["kickoff_utc"] = pd.Timestamp("2013-09-01", tz="UTC")
    last_week = games.index[-4:]
    games.loc[last_week, "week"] = 99
    games.loc[last_week, "finished"] = False
    games.loc[last_week, ["home_score", "away_score", "result", "total"]] = np.nan
    passers = pd.DataFrame(columns=["game_id", "season", "posteam", "passer_player_id",
                                    "dropbacks", "qb_epa"])
    alone = engine.project(games, passers, games.loc[last_week[0], "game_id"])
    week = engine.slate(games, alone.frame, season=2013, week=99)
    assert list(week["game_id"]) == list(games.loc[last_week, "game_id"])
    first = week.iloc[0]
    assert first.projected_margin == pytest.approx(alone.game.margin)
    assert first.projected_total == pytest.approx(alone.game.total)


def test_a_game_is_left_out_of_the_record_it_is_judged_against():
    # A beat B by 30, lost by 3 away, lost by 17: +10 over the season.
    games = _games([(2020, "A", "B", 30, 0), (2020, "B", "A", 7, 4), (2020, "A", "B", 3, 20)])
    quality = backtest.season_quality(games).set_index(["game_id", "team"])["others"]
    # Judging game 0, A's other games are -3 and -17: -10 a game, and B's are +10.
    assert quality[("g0", "A")] == pytest.approx(-10.0)
    assert quality[("g0", "B")] == pytest.approx(10.0)
    # Including game 0 would have made A the better team at +3.3 a game.
    assert quality[("g2", "A")] == pytest.approx(13.5)


def test_the_oracle_knows_the_rest_of_the_season_and_nothing_about_the_game():
    games = _games([(2020, "A", "B", 30, 0), (2020, "B", "A", 7, 4), (2020, "A", "B", 3, 20)])
    held = games[["game_id", "season", "home_team", "away_team", "result", "spread_line"]].copy()
    held["spread_line"] = [3.0, -3.0, -3.0]
    held["projected_margin"] = [1.0, 1.0, 1.0]          # always the home team
    (row,) = backtest.oracle(games, held).to_dict("records")
    assert row["games"] == 3
    assert row["baseline"] == pytest.approx(200 / 3)    # home won two of three
    # Left out of its own game the oracle picks B, A, A, and is wrong every time:
    # each team's rest-of-season record points away from what it just did.
    assert row["oracle"] == pytest.approx(0.0)
    assert row["model"] == pytest.approx(200 / 3)
    assert row["market"] == pytest.approx(200 / 3)
    assert "ceiling" not in row
