"""Who is ruled out, counted in snaps."""

from __future__ import annotations

import numpy as np
import pandas as pd

from browns_report.projections import availability


def _snaps(rows):
    return pd.DataFrame(rows, columns=["season", "week", "team", "pfr_player_id",
                                       "offense_pct", "defense_pct"])


def _players(pairs):
    return pd.DataFrame(pairs, columns=["gsis_id", "pfr_id"])


def test_a_usual_share_is_taken_from_earlier_weeks_only():
    snaps = _snaps([(2024, w, "CLE", "P1", 1.0 if w < 3 else 0.0, 0.0) for w in range(1, 5)])
    shares = availability.usual_share(snaps).set_index("week")
    assert np.isnan(shares.loc[1, "offense_usual"])      # nothing before week 1
    assert shares.loc[2, "offense_usual"] == 1.0
    assert shares.loc[4, "offense_usual"] == 2 / 3       # weeks 1-3: 1, 1, 0


def test_percentages_published_as_whole_numbers_are_read_as_shares():
    snaps = _snaps([(2024, 1, "CLE", "P1", 100.0, 50.0), (2024, 2, "CLE", "P1", 80.0, 40.0)])
    shares = availability.usual_share(snaps).set_index("week")
    assert shares.loc[2, "offense_usual"] == 1.0 and shares.loc[2, "defense_usual"] == 0.5


def test_out_counts_whole_doubtful_counts_less_and_questionable_not_at_all():
    snaps = _snaps([(2024, w, "CLE", pid, 1.0, 0.0)
                    for w in (1, 2) for pid in ("P1", "P2", "P3")])
    injuries = pd.DataFrame([
        (2024, 3, "CLE", "G1", "Out"), (2024, 3, "CLE", "G2", "Doubtful"),
        (2024, 3, "CLE", "G3", "Questionable")],
        columns=["season", "week", "team", "gsis_id", "report_status"])
    players = _players([("G1", "P1"), ("G2", "P2"), ("G3", "P3")])
    frame = availability.missing(injuries, snaps, players).frame.set_index(["week", "team"])
    assert frame.loc[(3, "CLE"), "offense_out"] == 1.0 + availability.DOUBTFUL_WEIGHT


def test_a_player_already_out_keeps_the_share_he_had_before():
    snaps = _snaps([(2024, 1, "CLE", "P1", 1.0, 0.0)])          # played week 1 only
    injuries = pd.DataFrame([(2024, w, "CLE", "G1", "Out") for w in (2, 3)],
                            columns=["season", "week", "team", "gsis_id", "report_status"])
    frame = availability.missing(injuries, snaps, _players([("G1", "P1")])).frame
    assert frame.set_index("week").loc[3, "offense_out"] == 1.0


def test_the_edge_runs_toward_the_side_with_more_of_its_snaps_available():
    missing = availability.Missing(frame=pd.DataFrame([
        (2024, 1, "CLE", 2.0, 0.0), (2024, 1, "PIT", 0.5, 1.0)],
        columns=["season", "week", "team", "offense_out", "defense_out"]))
    games = pd.DataFrame([{"season": 2024, "week": 1, "home_team": "CLE", "away_team": "PIT"}])
    edge = missing.edge(games)
    assert edge["home_offense"][0] == 2.0 and edge["away_defense"][0] == 1.0
    assert edge["offense_edge"][0] == -1.5          # the home team is missing more
    assert edge["edge"][0] == -1.5 + 1.0
    # a team with no row is missing nobody, not missing data
    away_only = missing.edge(pd.DataFrame([{"season": 2024, "week": 9,
                                            "home_team": "CLE", "away_team": "PIT"}]))
    assert away_only["edge"][0] == 0.0


def test_a_lookup_survives_the_types_each_source_publishes():
    """The injury file publishes a nullable season and a float week; the
    schedule publishes int32. A mismatch returned the default silently."""
    frame = pd.DataFrame({"season": pd.array([2024], dtype="Int64"),
                          "week": [3.0], "team": ["CLE"],
                          "offense_out": [1.5], "defense_out": [0.5]})
    games = pd.DataFrame({"season": np.array([2024], dtype="int32"),
                          "week": np.array([3], dtype="int32"),
                          "home_team": ["CLE"], "away_team": ["PIT"]})
    edge = availability.Missing(frame=frame).edge(games)
    assert edge["home_offense"][0] == 1.5 and edge["home_defense"][0] == 0.5
    assert edge["edge"][0] == -2.0
