"""Matchup edges on small hand-built windows."""

from __future__ import annotations

import pandas as pd
import pytest

from browns_report.metrics import matchups
from browns_report.metrics.profile import WindowProfile, WindowSpec, rank_frame


def _window(label: str, offense: dict, defense: dict, league: dict, games: dict,
            st: dict | None = None) -> WindowProfile:
    off = pd.DataFrame(offense)
    dfn = pd.DataFrame(defense)
    special = pd.DataFrame(st or {"st_oa_per_game": {t: 0.0 for t in games}})
    drives = pd.DataFrame({"red_zone_td_rate": {t: 0.55 for t in games}})
    window = WindowProfile(spec=WindowSpec(label, 2026), games=games, offense=off, defense=dfn,
                           drives_offense=drives, drives_defense=drives, special_teams=special)
    window.league = {"offense": pd.Series(league), "defense": pd.Series(league),
                     "drives_offense": pd.Series({"red_zone_td_rate": 0.55})}
    window.ranks = {"offense": rank_frame(off, side="offense"),
                    "defense": rank_frame(dfn, side="defense"),
                    "drives_offense": rank_frame(drives, side="offense"),
                    "drives_defense": rank_frame(drives, side="defense"),
                    "special_teams": rank_frame(special, side="special_teams")}
    return window


GAMES_1 = {"CLE": ["g1"], "TB": ["g2"], "JAX": ["g1"], "CIN": ["g2"]}
GAMES_4 = {t: ["a", "b", "c", "d"] for t in GAMES_1}


def _metrics(team_values: dict[str, float], metric: str) -> dict:
    return {metric: team_values}


@pytest.fixture
def windows():
    offense = {"epa_per_dropback": {"CLE": -0.20, "TB": 0.10, "JAX": 0.0, "CIN": 0.05},
               "hit_or_sack_rate": {"CLE": 0.12, "TB": 0.08, "JAX": 0.09, "CIN": 0.07}}
    defense = {"epa_per_dropback": {"CLE": -0.10, "TB": 0.15, "JAX": 0.0, "CIN": 0.02},
               "hit_or_sack_rate": {"CLE": 0.09, "TB": 0.06, "JAX": 0.08, "CIN": 0.10}}
    league = {"epa_per_dropback": 0.0, "hit_or_sack_rate": 0.09}
    return {
        "season": _window("season", offense, defense, league, GAMES_1),
        "prior": _window("prior", offense, defense, league, GAMES_4),
    }


PASS = next(s for s in matchups.UNIT_MATCHUPS if s.key == "pass")
PROTECTION = next(s for s in matchups.UNIT_MATCHUPS if s.key == "protection")


def test_weighted_window_is_used_when_present(windows):
    windows["blend"] = windows["season"]
    windows["blend"].prior_share = {"CLE": 0.3, "TB": 0.3}
    m = matchups.unit_matchup(windows, PASS, "CLE", "TB")
    assert m.window == "blend"
    assert m.offense.prior_share == 0.3


def test_without_a_weighted_window_the_season_is_used_once_both_teams_have_played(windows):
    assert matchups.unit_matchup(windows, PASS, "CLE", "TB").window == "season"
    windows["season"].games = {"CLE": ["g1"]}
    assert matchups.unit_matchup(windows, PASS, "CLE", "TB").window == "prior"


def test_expectation_delta_and_edge(windows):
    # CLE offense -0.20 + TB defense allows +0.15 - league 0.00 = -0.05.
    m = matchups.unit_matchup(windows, PASS, "CLE", "TB")
    assert m.expectation == pytest.approx(-0.05)
    assert m.delta == pytest.approx(-0.05)
    assert m.edge == "defense" and m.edge_team == "TB"
    # TB offense +0.10 + CLE defense -0.10 - 0 = 0.00: even.
    assert matchups.unit_matchup(windows, PASS, "TB", "CLE").edge == "even"


def test_lower_is_better_metrics_flip_the_sign(windows):
    # CLE offense 12% hit-or-sack + TB defense 6% - league 9% = 9%: delta 0.
    m = matchups.unit_matchup(windows, PROTECTION, "CLE", "TB")
    assert m.expectation == pytest.approx(0.09)
    assert m.edge == "even"
    # CIN offense 7% + CLE defense 9% - 9% = 7%: two points better than league.
    m = matchups.unit_matchup(windows, PROTECTION, "CIN", "CLE")
    assert m.delta == pytest.approx(0.02)
    assert m.edge == "offense"


def test_rate_expectations_stay_between_zero_and_one(windows):
    # CLE offense 5% hit-or-sack + TB defense allows 1% - league 9% = -3%:
    # held at 0%, and still an offense edge (9 points better than league).
    windows["season"].offense.loc["CLE", "hit_or_sack_rate"] = 0.05
    windows["season"].defense.loc["TB", "hit_or_sack_rate"] = 0.01
    m = matchups.unit_matchup(windows, PROTECTION, "CLE", "TB")
    assert m.expectation == 0.0
    assert m.delta == pytest.approx(0.09)
    assert m.edge == "offense"


def test_epa_gaps_convert_to_points_per_game(windows):
    # CLE throws 35 times a game; the passing matchup is 0.05 EPA per dropback
    # worse than league, so it is worth 35 * -0.05 = -1.75 points a game.
    windows["season"].offense["dropbacks_per_game"] = 35.0
    m = matchups.unit_matchup(windows, PASS, "CLE", "TB")
    assert m.volume_per_game == 35.0
    assert m.worth == pytest.approx(-1.75)
    # Rate matchups carry no volume: the gap speaks for itself.
    assert matchups.unit_matchup(windows, PROTECTION, "CLE", "TB").worth is None


def test_missing_team_is_unknown_not_even(windows):
    m = matchups.unit_matchup(windows, PASS, "CLE", "NYJ")
    assert m.edge == "unknown" and m.delta is None


def test_what_to_watch_ranks_by_threshold_units_and_is_order_independent(windows):
    ms = [matchups.unit_matchup(windows, PASS, "CLE", "TB"),        # 0.05 / 0.05 = 1.0
          matchups.unit_matchup(windows, PROTECTION, "CIN", "CLE"),  # 0.02 / 0.02 = 1.0
          matchups.unit_matchup(windows, PASS, "TB", "CLE")]         # even, excluded
    first = matchups.what_to_watch(ms)
    second = matchups.what_to_watch(list(reversed(ms)))
    assert [m.spec.key for m in first] == [m.spec.key for m in second] == ["pass", "protection"]


def test_special_teams_edge(windows):
    windows["season"].special_teams = pd.DataFrame({"st_oa_per_game": {"CLE": 1.5, "TB": 0.2}})
    windows["season"].ranks["special_teams"] = rank_frame(windows["season"].special_teams,
                                                          side="special_teams")
    edge = matchups.special_teams_edge(windows, ("CLE", "TB"))
    assert edge.window == "season"
    assert edge.difference == pytest.approx(1.3)
    assert edge.edge_team == "CLE"
    assert edge.ranks == {"CLE": 1, "TB": 2}
