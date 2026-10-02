"""Team, drive, special-teams and unit metrics on hand-built plays.

Every expected value here is worked out by hand in the comment beside it.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from browns_report.metrics import adjusted, drives, profile, results, special_teams, team, units
from browns_report.metrics.plays import prepare

UTC = timezone.utc

DEFAULTS = {
    "game_id": "2026_01_CLE_JAX", "season": 2026, "season_type": "REG", "week": 1,
    "home_team": "JAX", "away_team": "CLE", "posteam": "CLE", "defteam": "JAX",
    "play_id": 1, "down": 1.0, "ydstogo": 10.0, "yardline_100": 75.0,
    "yards_gained": 0.0, "play_type": "pass", "pass": 0.0, "rush": 0.0,
    "pass_attempt": 0.0, "rush_attempt": 0.0, "complete_pass": 0.0, "sack": 0.0,
    "qb_hit": 0.0, "qb_scramble": 0.0, "qb_kneel": 0.0, "qb_spike": 0.0,
    "two_point_attempt": 0.0, "interception": 0.0, "fumble": 0.0, "fumble_lost": 0.0,
    "epa": 0.0, "success": 0.0, "air_yards": None, "cpoe": None, "pass_oe": None,
    "pass_location": None, "run_location": None, "run_gap": None,
    "wp": 0.5, "half_seconds_remaining": 1000.0, "score_differential": 0.0,
    "tackled_for_loss": 0.0, "pass_defense_1_player_id": None,
    "forced_fumble_player_1_player_id": None,
    "third_down_converted": 0.0, "third_down_failed": 0.0,
    "fourth_down_converted": 0.0, "fourth_down_failed": 0.0,
    "field_goal_attempt": 0.0, "field_goal_result": None, "fg_prob": None,
    "extra_point_attempt": 0.0, "extra_point_result": None,
    "punt_attempt": 0.0, "punt_inside_twenty": 0.0, "kickoff_attempt": 0.0,
    "fixed_drive": 1.0, "fixed_drive_result": "Punt", "drive_first_downs": 0.0,
    "drive_inside20": 0.0, "posteam_score": 0.0, "posteam_score_post": 0.0,
    "game_seconds_remaining": 3000.0, "penalty": 0.0, "penalty_team": None,
    "penalty_yards": 0.0,
    "first_down_pass": 0.0, "first_down_rush": 0.0, "first_down_penalty": 0.0,
    "drive_time_of_possession": "2:30",
}


def plays(*rows: dict) -> pd.DataFrame:
    frame = pd.DataFrame([{**DEFAULTS, "play_id": i + 1, **row} for i, row in enumerate(rows)])
    return prepare(frame)


PASS = {"pass": 1.0, "pass_attempt": 1.0, "play_type": "pass"}
RUN = {"rush": 1.0, "rush_attempt": 1.0, "play_type": "run"}


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def test_scrimmage_excludes_two_point_kneels_spikes_and_missing_epa():
    p = plays(
        {**PASS, "epa": 0.5},
        {**PASS, "epa": 0.5, "two_point_attempt": 1.0},
        {**RUN, "epa": -0.1, "qb_kneel": 1.0},
        {**PASS, "epa": -0.1, "qb_spike": 1.0},
        {**RUN, "epa": None},
    )
    assert p["is_scrimmage"].tolist() == [True, False, False, False, False]


def test_dropbacks_include_sacks_and_scrambles_designed_runs_do_not():
    p = plays(
        {**PASS, "pass_attempt": 0.0, "sack": 1.0, "epa": -1.0},       # sack
        {"pass": 1.0, "rush_attempt": 1.0, "qb_scramble": 1.0, "play_type": "run", "epa": 0.4},
        {**RUN, "epa": 0.2},
    )
    assert p["is_dropback"].tolist() == [True, True, False]
    assert p["is_designed_run"].tolist() == [False, False, True]
    assert p["is_pass_attempt"].tolist() == [False, False, False]
    assert p["is_sack"].tolist() == [True, False, False]


def test_air_buckets_and_run_lanes():
    p = plays(
        {**PASS, "air_yards": 9.0, "pass_location": "left"},
        {**PASS, "air_yards": 10.0, "pass_location": "middle"},
        {**PASS, "air_yards": 20.0, "pass_location": "right"},
        {**RUN, "run_location": "left", "run_gap": "tackle"},
        {**RUN, "run_location": "middle", "run_gap": None},
        {**RUN, "run_location": "right", "run_gap": None},  # no gap: no lane
    )
    assert p["air_bucket"].tolist()[:3] == ["short", "intermediate", "deep"]
    lanes = p["run_lane"].tolist()[3:]
    # pandas stores the missing lane as NaN in a string column, not None.
    assert lanes[:2] == ["left tackle", "middle"] and pd.isna(lanes[2])


# ---------------------------------------------------------------------------
# Team totals and rates
# ---------------------------------------------------------------------------


@pytest.fixture
def small_game():
    return plays(
        # CLE offense: 2 dropbacks (one sack), 2 designed runs
        {**PASS, "epa": 1.0, "success": 1.0, "complete_pass": 1.0, "yards_gained": 25.0,
         "air_yards": 12.0, "cpoe": 10.0},
        {**PASS, "pass_attempt": 0.0, "sack": 1.0, "epa": -2.0},
        {**RUN, "epa": 0.3, "success": 1.0, "yards_gained": 12.0},
        {**RUN, "epa": -0.5, "yards_gained": -1.0},
        # JAX offense: one run
        {**RUN, "posteam": "JAX", "defteam": "CLE", "epa": 0.2, "success": 1.0, "yards_gained": 4.0},
    )


def test_offense_rates(small_game):
    totals = team.game_totals(small_game, "offense")
    cle = team.rates(totals[totals.team == "CLE"]).iloc[0]
    assert cle["plays"] == 4
    assert cle["epa_per_play"] == pytest.approx((1.0 - 2.0 + 0.3 - 0.5) / 4)   # -0.3
    assert cle["success_rate"] == pytest.approx(2 / 4)
    assert cle["epa_per_dropback"] == pytest.approx(-0.5)                     # (1 - 2) / 2
    assert cle["sack_rate"] == pytest.approx(0.5)
    assert cle["explosive_pass_rate"] == pytest.approx(0.5)                   # the 25-yarder
    assert cle["stuff_rate"] == pytest.approx(0.5)                            # the -1 run
    assert cle["explosive_run_rate"] == pytest.approx(0.5)                    # the 12-yarder
    assert cle["completion_rate"] == pytest.approx(1.0)                       # 1 of 1 attempt
    assert cle["adot"] == pytest.approx(12.0)
    assert cle["cpoe"] == pytest.approx(10.0)


def test_undefined_rates_are_nan_not_zero(small_game):
    totals = team.game_totals(small_game, "offense")
    jax = team.rates(totals[totals.team == "JAX"]).iloc[0]
    assert math.isnan(jax["epa_per_dropback"])
    assert math.isnan(jax["third_down_rate"])


def test_defense_rows_mirror_offense(small_game):
    offense = team.game_totals(small_game, "offense").set_index("team")
    defense = team.game_totals(small_game, "defense").set_index("team")
    assert defense.loc["JAX", "epa"] == pytest.approx(offense.loc["CLE", "epa"])
    league_off = offense[team.numeric_columns(offense.reset_index())].sum()
    league_def = defense[team.numeric_columns(defense.reset_index())].sum()
    assert league_off["epa"] == pytest.approx(league_def["epa"])
    assert league_off["plays"] == league_def["plays"]


# ---------------------------------------------------------------------------
# Drives
# ---------------------------------------------------------------------------


def test_drive_points_start_and_three_and_out():
    p = plays(
        # Drive 1: CLE from own 25, TD then extra point -> 7 points.
        {**PASS, "fixed_drive": 1.0, "fixed_drive_result": "Touchdown", "yardline_100": 75.0,
         "epa": 0.5, "yards_gained": 75.0, "drive_first_downs": 3.0,
         "posteam_score": 0.0, "posteam_score_post": 6.0, "drive_inside20": 1.0},
        {"play_type": "extra_point", "extra_point_attempt": 1.0, "down": None,
         "fixed_drive": 1.0, "fixed_drive_result": "Touchdown", "drive_inside20": 1.0,
         "posteam_score": 6.0, "posteam_score_post": 7.0, "drive_first_downs": 3.0},
        # Drive 2: JAX three-and-out from its own 40.
        {**RUN, "posteam": "JAX", "defteam": "CLE", "fixed_drive": 2.0, "yardline_100": 60.0,
         "fixed_drive_result": "Punt", "epa": -0.3},
        # Drive 3: CLE pick-six -> 0 points for the offense.
        {**PASS, "fixed_drive": 3.0, "fixed_drive_result": "Opp touchdown", "yardline_100": 80.0,
         "interception": 1.0, "epa": -6.0, "posteam_score": 7.0, "posteam_score_post": 7.0,
         "drive_first_downs": 1.0},
    )
    table = drives.drive_table(p).set_index("fixed_drive")
    assert table.loc[1.0, "points"] == 7
    assert table.loc[1.0, "start_yardline_100"] == 75.0
    assert bool(table.loc[2.0, "three_and_out"]) is True
    assert table.loc[3.0, "points"] == 0

    off = drives.game_totals(drives.drive_table(p), "offense")
    cle = drives.rates(profile.sum_window(off, {"CLE": ["2026_01_CLE_JAX"]})).iloc[0]
    assert cle["drives"] == 2
    assert cle["points_per_drive"] == pytest.approx(3.5)
    assert cle["start_own_yardline"] == pytest.approx((25 + 20) / 2)
    assert cle["red_zone_td_rate"] == pytest.approx(1.0)

    defense = drives.game_totals(drives.drive_table(p), "defense")
    cle_def = drives.rates(profile.sum_window(defense, {"CLE": ["2026_01_CLE_JAX"]})).iloc[0]
    assert cle_def["three_and_out_rate"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Special teams
# ---------------------------------------------------------------------------


def test_special_teams_credit_each_phase_to_its_club():
    p = plays(
        {"play_type": "field_goal", "field_goal_attempt": 1.0, "field_goal_result": "made",
         "fg_prob": 0.8, "epa": 1.2},
        {"play_type": "extra_point", "extra_point_attempt": 1.0, "extra_point_result": "good",
         "epa": 0.1},
        {"play_type": "punt", "punt_attempt": 1.0, "punt_inside_twenty": 1.0, "epa": 0.4},
        # kickoff: nflfastR's posteam is the receiving team (JAX)
        {"play_type": "kickoff", "kickoff_attempt": 1.0, "posteam": "JAX", "defteam": "CLE",
         "epa": 0.25},
    )
    totals = special_teams.game_totals(p).set_index("team")
    assert totals.loc["CLE", "fg_over_expected"] == pytest.approx(0.2)
    assert totals.loc["CLE", "punt_epa"] == pytest.approx(0.4)
    assert totals.loc["JAX", "punt_return_epa"] == pytest.approx(-0.4)
    assert totals.loc["JAX", "kick_return_epa"] == pytest.approx(0.25)
    assert totals.loc["CLE", "kick_coverage_epa"] == pytest.approx(-0.25)
    assert totals.loc["CLE", "st_epa"] == pytest.approx(1.2 + 0.1 + 0.4 - 0.25)
    # Special teams EPA is zero-sum across the two clubs.
    assert totals["st_epa"].sum() == pytest.approx(1.2 + 0.1)


def test_return_volume_at_league_quality_earns_nothing():
    # JAX receives three kickoffs, CLE one, all worth +0.3 to the returner:
    # league quality exactly. Raw EPA gives JAX +0.9 and CLE +0.3; over
    # average, both are zero.
    kick_to_jax = {"play_type": "kickoff", "kickoff_attempt": 1.0,
                   "posteam": "JAX", "defteam": "CLE", "epa": 0.3}
    kick_to_cle = {**kick_to_jax, "posteam": "CLE", "defteam": "JAX"}
    p = plays(kick_to_jax, kick_to_jax, kick_to_jax, kick_to_cle)
    totals = special_teams.game_totals(p)
    games = {"CLE": ["2026_01_CLE_JAX"], "JAX": ["2026_01_CLE_JAX"]}
    summed = profile.sum_window(totals, games)
    raw = summed.set_index("team")["kick_return_epa"]
    assert raw["JAX"] == pytest.approx(0.9) and raw["CLE"] == pytest.approx(0.3)
    league = profile.league_row(totals, games).iloc[0]
    oa = special_teams.over_average(summed, league).set_index("team")
    assert oa.loc["JAX", "kick_return_epa_oa"] == pytest.approx(0.0)
    assert oa.loc["CLE", "kick_return_epa_oa"] == pytest.approx(0.0)
    assert oa["st_oa"].sum() == pytest.approx(0.0)


def test_better_than_league_returns_score_positive():
    base = {"play_type": "kickoff", "kickoff_attempt": 1.0}
    p = plays({**base, "posteam": "JAX", "defteam": "CLE", "epa": 1.0},
              {**base, "posteam": "CLE", "defteam": "JAX", "epa": 0.0})
    totals = special_teams.game_totals(p)
    games = {"CLE": ["2026_01_CLE_JAX"], "JAX": ["2026_01_CLE_JAX"]}
    summed = profile.sum_window(totals, games)
    oa = special_teams.over_average(summed, profile.league_row(totals, games).iloc[0]).set_index("team")
    # League return EPA per kickoff is 0.5: JAX +0.5 over, CLE -0.5.
    assert oa.loc["JAX", "kick_return_epa_oa"] == pytest.approx(0.5)
    assert oa.loc["CLE", "kick_return_epa_oa"] == pytest.approx(-0.5)
    # Coverage mirrors it: CLE's coverage allowed 1.0 against a 0.5 average.
    assert oa.loc["CLE", "kick_coverage_epa_oa"] == pytest.approx(-0.5)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


def _finished(rows):
    start = datetime(2026, 9, 13, 17, tzinfo=UTC)
    return pd.DataFrame([
        {"game_id": gid, "season": 2026, "week": i + 1, "game_type": "REG",
         "kickoff_utc": start + timedelta(days=7 * i), "home_team": home, "away_team": away,
         "home_score": hs, "away_score": as_}
        for i, (gid, home, away, hs, as_) in enumerate(rows)])


def test_pythagorean_share():
    # 1.5 ** 2.37 = 2.6143; 2.6143 / 3.6143 = 0.7233
    assert results.pythagorean_share(300, 200) == pytest.approx(0.7233, abs=1e-4)
    assert results.pythagorean_share(0, 0) is None


def test_record_and_luck():
    finished = _finished([
        ("g1", "JAX", "CLE", 34, 10),
        ("g2", "CLE", "PIT", 20, 17),
        ("g3", "CLE", "BAL", 21, 21),
    ])
    games = results.team_games(finished)
    rec = results.record(games[games.team == "CLE"])
    assert (rec.label, rec.points_for, rec.points_against) == ("1-1-1", 51, 72)
    share = results.pythagorean_share(51, 72)
    assert rec.expected_wins == pytest.approx(3 * share)
    assert rec.luck == pytest.approx(1.5 - 3 * share)


# ---------------------------------------------------------------------------
# Windows, ranks and trends
# ---------------------------------------------------------------------------


def test_last_n_takes_the_most_recent_games_across_a_bye():
    finished = _finished([
        ("g1", "CLE", "A", 1, 0), ("g2", "B", "C", 1, 0),  # CLE idle in week 2
        ("g3", "CLE", "D", 1, 0), ("g4", "E", "CLE", 1, 0),
    ])
    games = profile.games_by_team(finished, season=2026, last_n=2)
    assert games["CLE"] == ["g3", "g4"]


def test_ranks_follow_direction_and_side():
    frame = pd.DataFrame({"epa_per_play": [0.1, -0.2, 0.3], "adot": [7.0, 9.0, 8.0]},
                         index=["A", "B", "C"])
    offense = profile.rank_frame(frame, side="offense")
    defense = profile.rank_frame(frame, side="defense")
    assert offense["epa_per_play"].to_dict() == {"A": 2, "B": 3, "C": 1}
    assert defense["epa_per_play"].to_dict() == {"A": 2, "B": 1, "C": 3}  # least allowed is best
    assert offense["adot"].to_dict() == {"A": 3, "B": 1, "C": 2}          # neutral: highest first


def test_rolling_rate_sums_before_dividing():
    totals = pd.DataFrame({"game_id": ["g1", "g2"], "epa": [1.0, 0.0], "plays": [1.0, 3.0]})
    series = profile.weekly_series(totals, ["g1", "g2"], rate="epa_per_play", rolling=2)
    assert series["epa_per_play"].tolist() == [1.0, 0.0]
    # (1 + 0) / (1 + 3) = 0.25, not the mean of 1.0 and 0.0
    assert series["epa_per_play_rolling2"].tolist() == [1.0, 0.25]


# ---------------------------------------------------------------------------
# Traditional team stats
# ---------------------------------------------------------------------------


def test_traditional_team_stats_per_game():
    p = plays(
        # CLE: a 15-yard completion for a first down, a 7-yard sack (nflfastR
        # marks sacks pass_attempt = 1), a 5-yard scramble.
        {**PASS, "epa": 0.5, "complete_pass": 1.0, "yards_gained": 15.0, "first_down_pass": 1.0},
        {**PASS, "sack": 1.0, "epa": -1.0, "yards_gained": -7.0},
        {"pass": 1.0, "rush_attempt": 1.0, "qb_scramble": 1.0, "play_type": "run",
         "epa": 0.2, "yards_gained": 5.0},
        # JAX: a lost fumble on a 3-yard run, and an interception.
        {**RUN, "posteam": "JAX", "defteam": "CLE", "epa": -2.0, "yards_gained": 3.0,
         "fumble": 1.0, "fumble_lost": 1.0},
        {**PASS, "posteam": "JAX", "defteam": "CLE", "epa": -3.0, "interception": 1.0},
    )
    schedule = _finished([("2026_01_CLE_JAX", "JAX", "CLE", 34, 10)])
    window = profile.build_window(p, drives.drive_table(p), schedule,
                                  profile.WindowSpec("season", 2026))
    cle = window.offense.loc["CLE"]
    assert cle["total_yards_per_game"] == pytest.approx(13)      # 15 - 7 + 5
    assert cle["pass_yards_per_game"] == pytest.approx(8)        # net of the sack
    assert cle["rush_yards_per_game"] == pytest.approx(5)
    assert cle["yards_per_play"] == pytest.approx(13 / 3)
    assert cle["yards_per_attempt"] == pytest.approx(15)         # sack not an attempt
    assert cle["first_downs_per_game"] == pytest.approx(1)
    assert cle["sacks_per_game"] == pytest.approx(1)
    assert cle["giveaways_per_game"] == pytest.approx(0)
    assert window.defense.loc["CLE", "giveaways_per_game"] == pytest.approx(2)  # takeaways
    assert cle["turnover_margin_per_game"] == pytest.approx(2)
    assert window.offense.loc["JAX", "turnover_margin_per_game"] == pytest.approx(-2)
    assert window.league["offense"]["turnover_margin_per_game"] == 0.0

    assert window.scoring.loc["CLE", "points_per_game"] == 10
    assert window.scoring.loc["CLE", "points_allowed_per_game"] == 34
    assert window.league["scoring"]["points_per_game"] == pytest.approx(22)
    assert window.ranks["scoring"].loc["JAX", "points_allowed_per_game"] == 1
    assert window.drives_offense.loc["CLE", "time_of_possession_per_game"] == pytest.approx(150)


def test_clock_seconds():
    assert drives.clock_seconds("2:31") == 151
    assert math.isnan(drives.clock_seconds(None))
    assert math.isnan(drives.clock_seconds("n/a"))


# ---------------------------------------------------------------------------
# Tempo and coaching
# ---------------------------------------------------------------------------


def test_neutral_pace_measures_gaps_within_a_drive_and_drops_stoppages():
    p = plays(
        {**RUN, "epa": 0.1, "game_seconds_remaining": 3000.0},
        {**RUN, "epa": 0.1, "game_seconds_remaining": 2970.0},   # 30 s
        {**PASS, "epa": 0.1, "game_seconds_remaining": 2940.0},  # 30 s
        {**PASS, "epa": 0.1, "game_seconds_remaining": 2740.0},  # 200 s: a stoppage, dropped
        {**RUN, "epa": 0.1, "game_seconds_remaining": 2700.0, "fixed_drive": 2.0},  # new drive
    )
    totals = team.game_totals(p, "offense")
    cle = team.rates(totals[totals.team == "CLE"]).iloc[0]
    assert cle["neutral_seconds_per_play"] == pytest.approx(30.0)


def test_coaching_fourth_downs_and_penalties():
    from browns_report.metrics import coaching

    p = plays(
        {**RUN, "down": 4.0, "ydstogo": 1.0, "epa": 0.5},                       # go, short
        {"play_type": "punt", "punt_attempt": 1.0, "down": 4.0, "ydstogo": 8.0},  # punt
        {"play_type": "field_goal", "field_goal_attempt": 1.0, "down": 4.0,
         "ydstogo": 2.0, "field_goal_result": "made", "fg_prob": 0.9},            # kick, short
        {**PASS, "epa": -0.2, "penalty": 1.0, "penalty_team": "CLE", "penalty_yards": 10.0},
        {**RUN, "epa": -0.2, "penalty": 1.0, "penalty_team": "CLE", "penalty_yards": 5.0},
        {**RUN, "epa": 0.0, "penalty": 1.0, "penalty_team": "JAX", "penalty_yards": 15.0},
    )
    totals = coaching.game_totals(p)
    rates = coaching.rates(profile.sum_window(totals, {"CLE": ["2026_01_CLE_JAX"],
                                                       "JAX": ["2026_01_CLE_JAX"]})).set_index("team")
    assert rates.loc["CLE", "fourth_down_go_rate"] == pytest.approx(1 / 3)
    assert rates.loc["CLE", "short_fourth_down_go_rate"] == pytest.approx(1 / 2)
    assert rates.loc["CLE", "penalties_per_game"] == 2
    assert rates.loc["CLE", "penalty_yards_per_game"] == 15
    assert rates.loc["JAX", "penalties_per_game"] == 1
    assert math.isnan(rates.loc["JAX", "fourth_down_go_rate"])


def test_a_window_with_no_games_is_empty_not_an_error():
    p = plays({**PASS, "epa": 0.1})
    window = profile.build_window(p, drives.drive_table(p), _finished([]).reindex(
        columns=["game_id", "season", "week", "game_type", "kickoff_utc", "home_team",
                 "away_team", "home_score", "away_score"]),
        profile.WindowSpec("season", 2026))
    assert window.games == {}
    assert window.offense.empty and window.special_teams.empty


# ---------------------------------------------------------------------------
# Adjustment and units
# ---------------------------------------------------------------------------


def test_adjustment_credits_the_offense_not_the_schedule():
    rows = []
    # A's offense is genuinely good (+0.3 over B's). C's defense is soft: any
    # offense gains 0.4 more against it. B only ever plays C, so B's raw
    # EPA/play is flattered by its schedule.
    for i in range(60):
        rows.append({**PASS, "posteam": "A", "defteam": "B", "home_team": "A", "epa": 0.3})
        rows.append({**PASS, "posteam": "A", "defteam": "C", "home_team": "A", "epa": 0.7})
        rows.append({**PASS, "posteam": "B", "defteam": "C", "home_team": "B", "epa": 0.4})
    p = plays(*rows)
    raw = p.groupby("posteam")["epa"].mean()
    assert raw["B"] < raw["A"]
    adj = adjusted.adjusted_epa(p, alpha=1.0).set_index("team")
    assert adj.loc["A", "off_adj"] - adj.loc["B", "off_adj"] == pytest.approx(0.3, abs=0.05)
    assert adj.loc["C", "def_adj"] > adj.loc["B", "def_adj"]


def test_pass_grid_and_run_lanes():
    p = plays(
        {**PASS, "air_yards": 5.0, "pass_location": "left", "complete_pass": 1.0, "epa": 0.5},
        {**PASS, "air_yards": 25.0, "pass_location": "right", "epa": -0.4},
        {**RUN, "run_location": "left", "run_gap": "end", "yards_gained": 6.0, "epa": 0.2,
         "success": 1.0},
    )
    grid = units.pass_grid(p, team="CLE", side="offense", game_ids=["2026_01_CLE_JAX"])
    assert len(grid) == 9
    cell = grid[(grid.depth == "short") & (grid.direction == "left")].iloc[0]
    assert (cell["attempts"], cell["completion_rate"]) == (1, 1.0)
    lanes = units.run_lanes(p, team="CLE", side="offense", game_ids=["2026_01_CLE_JAX"]).set_index("lane")
    assert lanes.loc["left end", "yards_per_carry"] == 6.0
    assert math.isnan(lanes.loc["middle", "yards_per_carry"])
    assert units.matchup_expectation(0.1, 0.05, 0.0) == pytest.approx(0.15)
    assert math.isnan(units.matchup_expectation(0.1, math.nan, 0.0))


def test_the_ridge_solve_matches_a_dense_least_squares_reference():
    """`metrics.adjusted` fits its own ridge rather than importing one, so the
    fit is held to the textbook equivalent: least squares on the design with
    sqrt(alpha) penalty rows appended and an unpenalised intercept column.

    Written when Windows Application Control blocked scikit-learn's DLL and
    every local build stopped; the dependency went with it.
    """
    import numpy as np
    from scipy import sparse

    from browns_report.metrics.adjusted import _ridge

    rng = np.random.default_rng(11)
    rows, cols, alpha = 400, 7, 9.0
    dense = rng.normal(size=(rows, cols))
    target = dense @ rng.normal(size=cols) + 3.5 + rng.normal(scale=0.4, size=rows)
    beta, intercept = _ridge(sparse.csr_matrix(dense), target, alpha)

    # The same problem, written out: an intercept column that the penalty rows
    # leave alone.
    design = np.column_stack([dense, np.ones(rows)])
    penalty = np.zeros((cols, cols + 1))
    penalty[:cols, :cols] = np.sqrt(alpha) * np.eye(cols)
    stacked = np.vstack([design, penalty])
    answer = np.linalg.lstsq(stacked, np.concatenate([target, np.zeros(cols)]), rcond=None)[0]

    assert np.allclose(beta, answer[:cols], atol=1e-8)
    assert abs(intercept - answer[cols]) < 1e-8
