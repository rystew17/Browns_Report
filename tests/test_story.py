"""The story engine: what each team is good and bad at, and where they meet.

Pinned here are the rules the reader set on 2026-09-17: story over random
figures, no figure without its meaning, no bare EPA, no em dashes, and nothing
about a "direction of travel".
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from browns_report.insight import story
from browns_report.metrics import matchups as mu
from browns_report.report import view

EM_DASH = "—"
BARE_EPA = re.compile(r"[+−-]0\.\d{3}")


def _row(source, metric, cells):
    row = view.Row(label=metric, glossary=metric, kind="number", source=source,
                   metric=metric, direction=True)
    for team, (value, rank) in cells.items():
        row.cells[("blend", team)] = view.Cell(value, rank, 32)
    return row


def _rows(**by_team):
    """Rows for (source, metric) keys: value/rank per team."""
    keys = {}
    for team, stats in by_team.items():
        for key, cell in stats.items():
            keys.setdefault(key, {})[team] = cell
    return [_row(source, metric, cells) for (source, metric), cells in keys.items()]


CLE = {
    ("scoring", "points_per_game"): (18.3, 32),
    ("offense", "epa_per_dropback"): (-0.111, 31),
    ("offense", "yards_per_attempt"): (7.4, 11),        # disagrees with the passing rank
    ("offense", "sack_rate"): (0.099, 32),
    ("offense", "giveaways_per_game"): (1.5, 29),
    ("defense", "epa_per_designed_run"): (-0.067, 4),
    ("defense", "rush_yards_per_game"): (98.0, 6),
    ("scoring", "points_allowed_per_game"): (21.0, 16),  # middling: not a story
    ("special_teams", "st_oa_per_game"): (2.2, 5),
}


def test_a_team_leads_with_its_worst_traits_in_plain_units():
    said = " ".join(story.identity(_rows(CLE=CLE), "CLE"))
    assert said.startswith("On offense, Cleveland struggles to score (18.3 points a game, "
                           "worst in the league) and can't protect its quarterback")
    assert "can't protect its quarterback (sacked on 9.9% of dropbacks" in said
    # Only the two most extreme weaknesses on a side are told.
    assert "gives the ball away" not in said
    assert "stops the run (98 rushing yards allowed a game, 6th in the league)" in said
    assert "wins on special teams (about 2.2 points a game better than an average unit" in said
    assert "points allowed" not in said


def test_a_figure_that_disagrees_with_its_theme_is_left_out():
    """Throwing ranked 31st while yards per attempt ranked 11th would have read
    "can't move the ball through the air (7.4 yards a pass attempt, 11th)"."""
    rows = _rows(CLE={("offense", "epa_per_dropback"): (-0.111, 31),
                      ("offense", "yards_per_attempt"): (7.4, 11)})
    said = " ".join(story.identity(rows, "CLE"))
    assert "can't move the ball through the air (31st in the league)" in said
    assert "7.4" not in said


def test_no_story_prints_a_bare_efficiency_value_or_an_em_dash():
    rows = _rows(CLE=CLE)
    said = " ".join(story.identity(rows, "CLE"))
    assert not BARE_EPA.search(said) and EM_DASH not in said


def test_a_middling_team_says_so_rather_than_inventing_a_story():
    rows = _rows(CLE={("scoring", "points_per_game"): (22.0, 16)})
    assert "middle of the league" in story.identity(rows, "CLE")[0]


def _matchup(key, off_rank, def_rank, edge, worth=None, off_value=0.2, def_value=0.15):
    spec = next(s for s in mu.UNIT_MATCHUPS if s.key == key)
    return mu.Matchup(spec=spec, window="blend", offense=mu.Side("CLE", off_value, off_rank, 1),
                      defense=mu.Side("TB", def_value, def_rank, 1), league=0.0, teams=32,
                      expectation=0.0, delta=0.1, edge=edge, worth=worth)


def test_a_meeting_names_both_sides_and_who_it_favors():
    what, meaning = story.meeting(_matchup("pass", 31, 12, "defense", worth=-7.5))
    assert what == ("When Cleveland throws, a passing game that ranks 31st in the league meets "
                    "a Tampa Bay pass defense that ranks 12th.")
    assert meaning == "That favors Tampa Bay by about 7.5 points a game."
    assert EM_DASH not in what + meaning and not BARE_EPA.search(what + meaning)


def test_weakness_against_weakness_and_strength_against_strength_are_told():
    _, both_bad = story.meeting(_matchup("third_down", 30, 29, "even", off_value=0.30,
                                         def_value=0.46))
    assert both_bad == "Neither side is good at this, so something has to give."
    _, both_good = story.meeting(_matchup("run", 3, 2, "even"))
    assert both_good == "Strength meets strength here."


def test_the_decisive_meetings_come_first():
    ordered = story.matchup_story([_matchup("run", 16, 16, "even"),
                                   _matchup("pass", 31, 12, "defense", worth=-7.5),
                                   _matchup("red_zone", 32, 8, "defense", off_value=0.49,
                                            def_value=0.58)])
    assert ordered[0].startswith("When Cleveland throws")
    assert ordered[1].startswith("In the red zone")


def _health(team, unit_key, label, availability, missing=(), doubtful=()):
    unit = SimpleNamespace(unit=unit_key, label=label)
    return SimpleNamespace(club=team, band_value=availability,
                           detail={"unit": unit, "missing": list(missing),
                                   "doubtful": list(doubtful)})


def test_who_is_missing_is_named_with_what_it_costs():
    found = [_health("CLE", "RB", "Backfield", 0.92, missing=[("Dylan Sampson", "Injured Reserve", 0.0)]),
             _health("TB", "CB", "Cornerbacks", 0.94,
                     doubtful=[("Jacob Parrish", "Questionable", 0.65),
                               ("Nobody Listed", "Unspecified", 0.66)])]
    said = story.health_story(found, ("CLE", "TB"))
    assert said[0] == ("Cleveland is without running back Dylan Sampson (on injured reserve), "
                       "about 8% of the running backs' usual snaps.")
    assert said[1] == ("Tampa Bay's cornerback Jacob Parrish is questionable; players listed "
                       "questionable have played 65% of the time.")
    assert story.health_brief(found, ("CLE", "TB")) == (
        "Cleveland is without running back Dylan Sampson; Tampa Bay has one cornerback "
        "listed questionable.")
    # "Unspecified" is a gap in the report, not a designation.
    assert "Nobody Listed" not in " ".join(said)
    assert story.health_story([], ("CLE", "TB")) == [
        "Neither team is missing a player it normally relies on."]


def test_the_depth_chart_is_checked_against_who_plays():
    listed = SimpleNamespace(club="CLE", band_value=0.20,
                             detail={"player": "Myles Harden", "unit": "CB", "listed_rank": 1})
    assert story.depth_story([listed]) == [
        "Cleveland's depth chart lists Myles Harden first at cornerback, but he has played "
        "only 20% of the snaps there, so the chart overstates his role."]


def test_a_player_is_described_against_his_position_not_by_raw_efficiency():
    finding = SimpleNamespace(aspect="epa_per_target", percentile=94.0, value=1.292,
                              subject="Denzel Boston", detail={"share": 0.27})
    said = story.player_story([finding])[0]
    assert said == ("Denzel Boston, on the field for 27% of snaps, has been among the more "
                    "efficient receivers and tight ends per target (better than 94% of them).")
    assert "1.29" not in said


@pytest.mark.parametrize("played, expected", [
    ({"CLE": 0, "TB": 0}, "Neither team has played in 2026 yet"),
    ({"CLE": 1, "TB": 1}, "With only one game played this season"),
    ({"CLE": 6, "TB": 6}, ""),
])
def test_the_sample_is_said_plainly(played, expected):
    said = story.sample_story(played, ("CLE", "TB"), 2026)
    assert said.startswith(expected) if expected else said == ""


def test_cities_are_how_a_game_is_talked_about():
    assert story.city("TB") == "Tampa Bay" and story.city("CLE") == "Cleveland"
    assert story.city("NYG") == "New York"


def test_several_uncertain_players_share_one_explanation():
    found = [_health("CLE", "OL", "Offensive line", 0.9,
                     doubtful=[("Elgton Jenkins", "Questionable", 0.65),
                               ("Teven Jenkins", "Questionable", 0.65),
                               ("Dawand Jones", "Questionable", 0.65)])]
    said = story.health_story(found, ("CLE",))
    assert said == ["Cleveland's offensive linemen Elgton Jenkins, Teven Jenkins and Dawand Jones "
                    "are questionable; players listed questionable have played 65% of the time."]


def test_several_starters_who_barely_play_are_told_in_one_sentence():
    def flag(player, unit, share):
        return SimpleNamespace(club="CLE", band_value=share,
                               detail={"player": player, "unit": unit, "listed_rank": 1})
    said = story.depth_story([flag("Myles Harden", "CB", 0.20),
                              flag("Easton Mascarenas-Arnold", "LB", 0.12)])
    assert said == ["Cleveland's depth chart lists two starters who have barely played: Myles "
                    "Harden at cornerback (20% of the snaps) and Easton Mascarenas-Arnold at "
                    "linebacker (12% of the snaps). The chart overstates their roles."]
