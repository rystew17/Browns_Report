"""Per-player metrics and card selection -- offline, on hand-built plays."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from browns_report.metrics import players, select_cards
from browns_report.metrics.injuries import PlayerInjury
from tests.test_metrics import PASS, RUN, plays

GAME = "2026_01_CLE_JAX"


@pytest.fixture
def game_plays():
    return plays(
        # Watson: 15-yard completion for a first down, an incompletion, a sack.
        {**PASS, "passer_player_id": "QB1", "receiver_player_id": "WR1", "epa": 0.8,
         "qb_epa": 0.8, "complete_pass": 1.0, "yards_gained": 15.0, "air_yards": 9.0,
         "yards_after_catch": 6.0, "cpoe": 12.0, "first_down_pass": 1.0, "success": 1.0},
        {**PASS, "passer_player_id": "QB1", "receiver_player_id": "WR2", "epa": -0.6,
         "qb_epa": -0.6, "yards_gained": 0.0, "air_yards": 20.0, "cpoe": -8.0},
        {**PASS, "passer_player_id": "QB1", "pass_attempt": 0.0, "sack": 1.0,
         "epa": -1.4, "qb_epa": -1.4, "yards_gained": -7.0},
        # Judkins: two carries, one stuffed.
        {**RUN, "rusher_player_id": "RB1", "epa": 0.4, "yards_gained": 12.0,
         "success": 1.0, "first_down_rush": 1.0},
        {**RUN, "rusher_player_id": "RB1", "epa": -0.5, "yards_gained": -1.0},
    )


def test_passing_totals_and_rates(game_plays):
    totals = players.sum_games(players.game_totals(game_plays, "passing"), [GAME])
    row = players.rates(totals, "passing").set_index("player_id").loc["QB1"]
    assert row["dropbacks"] == 3 and row["attempts"] == 2 and row["completions"] == 1
    assert row["epa_per_dropback"] == pytest.approx((0.8 - 0.6 - 1.4) / 3)
    assert row["completion_rate"] == pytest.approx(0.5)
    assert row["yards_per_attempt"] == pytest.approx(7.5)
    assert row["adot"] == pytest.approx(14.5)          # (9 + 20) / 2
    assert row["cpoe"] == pytest.approx(2.0)           # (12 - 8) / 2
    assert row["sack_rate"] == pytest.approx(1 / 3)
    assert row["first_down_rate"] == pytest.approx(0.5)


def test_rushing_and_receiving_rates(game_plays):
    rushing = players.rates(
        players.sum_games(players.game_totals(game_plays, "rushing"), [GAME]), "rushing")
    back = rushing.set_index("player_id").loc["RB1"]
    assert back["carries"] == 2 and back["yards_per_carry"] == pytest.approx(5.5)
    assert back["run_success_rate"] == pytest.approx(0.5)
    assert back["stuff_rate"] == pytest.approx(0.5)

    receiving = players.rates(
        players.sum_games(players.game_totals(game_plays, "receiving"), [GAME]), "receiving")
    caught = receiving.set_index("player_id").loc["WR1"]
    assert caught["targets"] == 1 and caught["catch_rate"] == 1.0
    assert caught["yac_per_reception"] == pytest.approx(6.0)
    missed = receiving.set_index("player_id").loc["WR2"]
    assert missed["catch_rate"] == 0.0
    assert math.isnan(missed["yards_per_reception"])   # no catch: undefined, not zero


def test_shares_are_within_the_team(game_plays):
    receiving = players.shares(players.rates(
        players.sum_games(players.game_totals(game_plays, "receiving"), [GAME]), "receiving"))
    by_player = receiving.set_index("player_id")
    assert by_player.loc["WR1", "target_share"] == pytest.approx(0.5)
    # 9 of 29 air yards, so WOPR = 1.5 * 0.5 + 0.7 * (9/29).
    assert by_player.loc["WR1", "wopr"] == pytest.approx(1.5 * 0.5 + 0.7 * (9 / 29))


def test_ranks_are_within_the_position_and_follow_direction():
    frame = pd.DataFrame({
        "player_id": ["a", "b", "c", "d"], "team": ["CLE"] * 4,
        "unit": ["passing", "passing", "passing", "rushing"],
        "epa_per_dropback": [0.3, -0.1, 0.1, 5.0],
        "sack_rate": [0.10, 0.02, 0.06, 0.0],
        "adot": [9.0, 12.0, 7.0, 0.0],
    })
    out = players.rank_within_position(
        frame, ["epa_per_dropback", "sack_rate", "adot"]).set_index("player_id")
    # Higher EPA is better; lower sack rate is better.
    assert out.loc["a", "epa_per_dropback_rank"] == 1
    assert out.loc["b", "epa_per_dropback_rank"] == 3
    assert out.loc["b", "sack_rate_rank"] == 1
    assert out.loc["a", "sack_rate_rank"] == 3
    # Ranked against his own position only: three passers, not four players.
    assert out.loc["a", "epa_per_dropback_of"] == 3
    # aDOT has no good direction, so it is not ranked at all.
    assert "adot_rank" not in out.columns


def test_the_qualifier_scales_with_games_played():
    """A season-sized minimum ranks nobody in September: 40 dropbacks left
    five of thirty-seven passers qualified after week 1."""
    column, minimum = players.qualifier_for("passing", 1)
    assert (column, minimum) == ("dropbacks", 10.0)
    assert players.qualifier_for("passing", 17)[1] == 170.0
    # A handful of snaps never qualifies, however few games have been played.
    assert players.qualifier_for("receiving", 0)[1] >= 3

    week_one = pd.DataFrame({"player_id": ["a", "b"], "games": [1, 1],
                             "dropbacks": [27.0, 4.0]})
    assert players.qualified(week_one, "passing").tolist() == [True, False]


def test_unqualified_players_are_not_ranked():
    frame = pd.DataFrame({
        "player_id": ["a", "b"], "team": ["CLE"] * 2, "unit": ["receiving"] * 2,
        "games": [17, 17], "targets": [140, 2], "epa_per_target": [0.1, 3.0],
    })
    eligible = players.qualified(frame, "receiving")
    out = players.rank_within_position(frame, ["epa_per_target"],
                                       eligible=eligible).set_index("player_id")
    assert out.loc["a", "epa_per_target_rank"] == 1
    assert math.isnan(out.loc["b", "epa_per_target_rank"])
    assert out.loc["a", "epa_per_target_of"] == 1


def test_percentiles_only_rank_the_qualified():
    frame = pd.DataFrame({
        "player_id": ["a", "b", "c"], "team": ["CLE"] * 3, "games": [17, 17, 17],
        "targets": [140, 130, 3], "epa_per_target": [0.5, 0.1, 2.0],
    })
    out = players.percentiles(frame, ["epa_per_target"], "receiving").set_index("player_id")
    assert out.loc["a", "epa_per_target_pct"] == pytest.approx(100.0)
    assert out.loc["b", "epa_per_target_pct"] == pytest.approx(50.0)
    # Three targets: not ranked at all rather than ranked first.
    assert math.isnan(out.loc["c", "epa_per_target_pct"])


# ---------------------------------------------------------------------------
# Card selection
# ---------------------------------------------------------------------------


def _shares(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["player", "unit", "share"])


def _listed(rows) -> pd.DataFrame:
    return pd.DataFrame([{"player": p, "unit": u, "slot": s, "rank": r, "gsis_id": None}
                         for p, u, s, r in rows])


def test_usage_picks_the_players_who_actually_played():
    shares = _shares([("Starter WR", "WR", 0.9), ("Second WR", "WR", 0.6),
                      ("Third WR", "WR", 0.4), ("Fringe WR", "WR", 0.1)])
    listed = _listed([("Starter WR", "WR", "wr", 1), ("Chart WR", "WR", "wr", 2)])
    cards = select_cards.select(shares, listed, [])
    receivers = [c.player for c in cards if c.unit == "WR"]
    # Three cleared 35% usage; the chart fills the fourth slot.
    assert receivers == ["Starter WR", "Second WR", "Third WR", "Chart WR"]
    assert [c.reason for c in cards if c.unit == "WR"][-1] == "depth chart"


def test_the_chart_fills_by_who_plays_not_by_slot_or_rank_order():
    """Cleveland's week 1 backfield, exactly as the chart and snaps had it.

    Slot order gives the card to the fullback (fb sorts before rb) and rank
    order gives it to a second running back who has not played a snap. Only
    usage picks the third-listed back who actually took the carries.
    """
    shares = _shares([("Quinshon Judkins", "RB", 0.579), ("Raheim Sanders", "RB", 0.316),
                      ("Michael Burton", "RB", 0.105), ("Dylan Sampson", "RB", 0.0)])
    listed = _listed([("Michael Burton", "RB", "fb", 1), ("Quinshon Judkins", "RB", "rb", 1),
                      ("Dylan Sampson", "RB", "rb", 2), ("Raheim Sanders", "RB", "rb", 3)])
    cards = [c for c in select_cards.select(shares, listed, []) if c.unit == "RB"]
    assert [c.player for c in cards] == ["Quinshon Judkins", "Raheim Sanders"]
    # Judkins cleared the usage bar; Sanders came off the chart at 31.6%.
    assert [c.reason for c in cards] == ["usage", "depth chart"]


def test_the_line_still_takes_five_different_slots():
    """Ordering by usage must not stack one slot: five linemen all near 100%."""
    shares = _shares([(f"OL {slot}", "OL", 0.99) for slot in ("lt", "lg", "c", "rg", "rt")]
                     + [("Backup C", "OL", 0.04)])
    listed = _listed([(f"OL {slot}", "OL", slot, 1) for slot in ("lt", "lg", "c", "rg", "rt")]
                     + [("Backup C", "OL", "c", 2)])
    cards = select_cards.select(shares, listed, [])
    assert sorted(c.player for c in cards if c.unit == "OL") == [
        "OL c", "OL lg", "OL lt", "OL rg", "OL rt"]


def test_a_player_ruled_out_is_replaced_and_the_promotion_is_marked():
    shares = _shares([("Hurt RB", "RB", 0.8), ("Backup RB", "RB", 0.2)])
    listed = _listed([("Hurt RB", "RB", "rb", 1), ("Backup RB", "RB", "rb", 2)])
    hurt = [PlayerInjury(team="CLE", player="Hurt RB", status="Out")]
    cards = {c.player: c for c in select_cards.select(shares, listed, hurt)}
    assert "Hurt RB" not in cards
    assert cards["Backup RB"].elevated and cards["Backup RB"].reason == "depth chart"


def test_specialists_are_found_whatever_case_the_slot_arrives_in():
    """The depth chart spells slots "PK" and "P"; the mapping spells them
    lower case. Matching one spelling left the card set with no kicker."""
    listed = _listed([("Andre Szmyt", "ST", "PK", 1), ("Corey Bojorquez", "ST", "P", 1),
                      ("Rex Sunahara", "ST", "LS", 1)])
    cards = select_cards.select(_shares([]), listed, [])
    assert [c.player for c in cards if c.unit == "ST"] == ["Andre Szmyt", "Corey Bojorquez"]


def test_the_template_is_filled_and_specialists_are_included():
    shares = _shares([])
    listed = _listed(
        [("QB One", "QB", "qb", 1)]
        + [(f"RB {i}", "RB", "rb", i) for i in (1, 2)]
        + [(f"WR {i}", "WR", "wr", i) for i in (1, 2, 3, 4)]
        + [(f"TE {i}", "TE", "te", i) for i in (1, 2)]
        + [(f"OL {slot}", "OL", slot, 1) for slot in ("lt", "lg", "c", "rg", "rt")]
        + [(f"DL {i}", "DL", slot, 1) for i, slot in enumerate(("lde", "ldt", "rdt", "rde"))]
        + [("DL 5", "DL", "lde", 2)]
        + [(f"LB {i}", "LB", slot, 1) for i, slot in enumerate(("wlb", "mlb", "slb"))]
        + [(f"CB {i}", "CB", slot, 1) for i, slot in enumerate(("lcb", "rcb", "nb"))]
        + [(f"S {i}", "S", slot, 1) for i, slot in enumerate(("fs", "ss"))]
        + [("The Kicker", "ST", "pk", 1), ("The Punter", "ST", "p", 1),
           ("The Snapper", "ST", "ls", 1)])
    cards = select_cards.select(shares, listed, [])
    assert select_cards.counts(cards) == {"QB": 1, "RB": 2, "WR": 4, "TE": 2, "OL": 5,
                                          "DL": 5, "LB": 3, "CB": 3, "S": 2, "ST": 2}
    specialists = [c.player for c in cards if c.unit == "ST"]
    assert specialists == ["The Kicker", "The Punter"]      # no long snapper card
    assert len(cards) == 29
