"""Depth chart, injury read-out, base rates and unit availability -- offline."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from browns_report.metrics import depth, injuries as injuries_mod, unit_health
from browns_report.metrics import injury_base_rates as rates_mod
from browns_report.metrics.units_map import unit_for_position, unit_for_slot

UTC = timezone.utc
CUTOFF = datetime(2026, 9, 18, 12, tzinfo=UTC)


# ---------------------------------------------------------------------------
# Unit mapping
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("slot, unit", [
    ("qb", "QB"), ("rb", "RB"), ("fb", "RB"), ("lt", "OL"), ("c", "OL"),
    ("ldt", "DL"), ("nt", "DL"), ("mlb", "LB"), ("lilb", "LB"), ("nb", "CB"),
    ("fs", "S"), ("pk", "ST"), ("p", "ST"), ("nonsense", None),
])
def test_slot_units_cover_both_fronts(slot, unit):
    assert unit_for_slot(slot) == unit


@pytest.mark.parametrize("position, unit", [
    ("QB", "QB"), ("HB", "RB"), ("T", "OL"), ("OL", "OL"), ("DE", "DL"),
    ("NT", "DL"), ("OLB", "LB"), ("DB", "CB"), ("SAF", "S"), ("K", "ST"), ("XX", None),
])
def test_position_units(position, unit):
    assert unit_for_position(position) == unit


# ---------------------------------------------------------------------------
# Depth chart
# ---------------------------------------------------------------------------

def _depth(dt: str, rows: list[tuple[str, str, int, str]]) -> pd.DataFrame:
    return pd.DataFrame([{
        "dt": dt, "team": "CLE", "pos_grp": "Base 4-3 D" if slot not in ("qb", "rb") else "3WR 1TE",
        "pos_abb": slot, "pos_name": slot.upper(), "pos_rank": rank, "player_name": player,
        "gsis_id": f"00-{player[:4]}", "espn_id": "1",
    } for slot, player, rank, _ in [(s, p, r, "") for s, p, r, _ in rows]])


def _history() -> pd.DataFrame:
    last_week = _depth("2026-09-10T12:00:00Z", [
        ("qb", "Starter QB", 1, ""), ("qb", "Backup QB", 2, ""),
        ("rb", "Old Starter", 1, ""), ("rb", "Young Back", 2, ""),
        ("lcb", "Gone Corner", 1, ""),
    ])
    this_week = _depth("2026-09-17T12:00:00Z", [
        ("qb", "Starter QB", 1, ""), ("qb", "Backup QB", 2, ""),
        ("rb", "Young Back", 1, ""), ("rb", "Old Starter", 2, ""),
        ("lcb", "New Corner", 1, ""),
    ])
    return pd.concat([last_week, this_week], ignore_index=True)


def test_listed_takes_the_latest_snapshot_and_maps_units():
    rows = depth.listed(_history(), team="CLE", as_of=CUTOFF)
    backfield = rows[rows.unit == "RB"].set_index("player")["rank"].to_dict()
    assert backfield == {"Young Back": 1, "Old Starter": 2}
    assert set(rows["unit"]) == {"QB", "RB", "CB"}


def test_a_chart_row_with_an_id_and_no_name_is_dropped():
    """nflverse publishes depth-chart rows carrying an ESPN id and no name:
    980 of 594,789 rows in 2026, across 22 clubs including Cleveland. NaN is
    truthy, so such a row reached `match_key` and crashed a league-wide build
    on `float.replace`. It is nobody, so it is not a row."""
    import numpy as np

    chart = _depth("2026-09-17T12:00:00Z", [("qb", "Starter QB", 1, ""),
                                            ("te", "Nameless", 3, "")])
    chart.loc[chart["player_name"] == "Nameless", "player_name"] = np.nan
    rows = depth.listed(chart, team="CLE", as_of=CUTOFF)
    assert list(rows["player"]) == ["Starter QB"]
    assert injuries_mod.match_key(np.nan) == ""


def test_movement_reads_promotions_arrivals_and_departures():
    moves = depth.changes_only(depth.movement(_history(), team="CLE", as_of=CUTOFF))
    changes = moves.set_index("player")["change"].to_dict()
    assert changes["Young Back"] == "promoted"
    assert changes["Old Starter"] == "demoted"
    assert changes["New Corner"] == "new"
    assert changes["Gone Corner"] == "removed"
    assert "Starter QB" not in changes          # unchanged rows are dropped


def _snaps() -> pd.DataFrame:
    return pd.DataFrame([
        {"game_id": "g1", "team": "CLE", "player": "Young Back", "pfr_player_id": "a",
         "position": "RB", "offense_snaps": 40, "defense_snaps": 0, "st_snaps": 2},
        {"game_id": "g1", "team": "CLE", "player": "Old Starter", "pfr_player_id": "b",
         "position": "RB", "offense_snaps": 10, "defense_snaps": 0, "st_snaps": 5},
        {"game_id": "g1", "team": "CLE", "player": "Starter QB", "pfr_player_id": "c",
         "position": "QB", "offense_snaps": 50, "defense_snaps": 0, "st_snaps": 0},
    ])


def test_snap_share_is_within_the_unit():
    shares = depth.snap_share(_snaps(), team="CLE", game_ids=["g1"], side="offense")
    by_player = shares.set_index("player")["share"].to_dict()
    assert by_player["Young Back"] == pytest.approx(0.8)
    assert by_player["Old Starter"] == pytest.approx(0.2)
    assert by_player["Starter QB"] == pytest.approx(1.0)


def test_special_teams_shares_are_measured_on_special_teams_snaps():
    """The counted column is st_snaps there; asking for it twice once left two
    columns named "snaps" and broke every build."""
    snaps = pd.concat([_snaps(), pd.DataFrame([
        {"game_id": "g1", "team": "CLE", "player": "The Kicker", "pfr_player_id": "k",
         "position": "K", "offense_snaps": 0, "defense_snaps": 0, "st_snaps": 6},
        {"game_id": "g1", "team": "CLE", "player": "The Punter", "pfr_player_id": "p",
         "position": "P", "offense_snaps": 0, "defense_snaps": 0, "st_snaps": 4},
    ])], ignore_index=True)
    shares = depth.snap_share(snaps, team="CLE", game_ids=["g1"], side="special")
    assert list(shares.columns).count("snaps") == 1
    kicker = shares[shares.player == "The Kicker"].iloc[0]
    assert kicker["unit"] == "ST" and kicker["share"] == pytest.approx(0.6)


def test_unit_shares_measure_each_unit_on_its_own_snaps():
    snaps = pd.concat([_snaps(), pd.DataFrame([
        {"game_id": "g1", "team": "CLE", "player": "The Corner", "pfr_player_id": "d",
         "position": "CB", "offense_snaps": 0, "defense_snaps": 45, "st_snaps": 3},
        {"game_id": "g1", "team": "CLE", "player": "The Kicker", "pfr_player_id": "k",
         "position": "K", "offense_snaps": 0, "defense_snaps": 0, "st_snaps": 6},
    ])], ignore_index=True)
    out = depth.unit_shares(snaps, team="CLE", game_ids=["g1"]).set_index("player")
    assert set(out["unit"]) == {"QB", "RB", "CB", "ST"}
    assert out.loc["The Corner", "share"] == pytest.approx(1.0)   # only corner
    assert out.loc["The Kicker", "share"] == pytest.approx(1.0)   # only specialist
    assert out.loc["Young Back", "share"] == pytest.approx(0.8)   # unchanged


def test_share_weights_fall_back_to_last_season_for_a_player_who_has_not_played():
    """Otherwise a player hurt since the opener has no snaps, and his absence
    costs a unit nothing."""
    columns = ["player", "pfr_player_id", "position", "unit", "share"]
    current = pd.DataFrame([["Healthy LB", "h", "LB", "LB", 1.0]], columns=columns)
    prior = pd.DataFrame([["Healthy LB", "h", "LB", "LB", 0.5],
                          ["Hurt LB", "x", "LB", "LB", 0.5]], columns=columns)
    out = depth.blended_shares(current, prior, 0.3).set_index("player")
    # 0.7 * 1.0 + 0.3 * 0.5 = 0.85 against 0.3 * 0.5 = 0.15; already normalized.
    assert out.loc["Healthy LB", "share"] == pytest.approx(0.85)
    assert out.loc["Hurt LB", "share"] == pytest.approx(0.15)
    assert out["share"].sum() == pytest.approx(1.0)


def test_blended_shares_renormalize_within_a_unit():
    columns = ["player", "pfr_player_id", "position", "unit", "share"]
    current = pd.DataFrame([["Only WR", "a", "WR", "WR", 1.0]], columns=columns)
    prior = pd.DataFrame(columns=columns)
    out = depth.blended_shares(current, prior, 0.3).set_index("player")
    assert out.loc["Only WR", "share"] == pytest.approx(1.0)
    assert depth.blended_shares(None, None, 0.3).empty


def test_disagreements_flag_both_directions():
    listed = depth.listed(_history(), team="CLE", as_of=CUTOFF - timedelta(days=7))
    flags = depth.disagreements(listed, depth.snap_share(_snaps(), team="CLE",
                                                         game_ids=["g1"], side="offense"))
    by_player = flags.set_index("player")["flag"].to_dict()
    # Last week's chart listed Old Starter first; he played 20% of back snaps.
    assert by_player["Old Starter"] == "listed first, played less"
    assert by_player["Young Back"] == "played, not listed first"


# ---------------------------------------------------------------------------
# Base rates
# ---------------------------------------------------------------------------

def _history_frames():
    injuries = pd.DataFrame([
        {"season": 2025, "week": 1, "gsis_id": f"p{i}", "report_status": status,
         "practice_status": practice}
        for i, (status, practice) in enumerate(
            [("Questionable", "Limited Participation in Practice")] * 60
            + [("Questionable", "Did Not Participate In Practice")] * 10
            + [("Out", "Did Not Participate In Practice")] * 40)
    ])
    played = {f"p{i}": (i % 3 != 0) for i in range(60)}           # 2/3 of limited play
    played.update({f"p{60 + i}": False for i in range(10)})       # none of the DNP
    played.update({f"p{70 + i}": False for i in range(40)})       # none of the Out
    snaps = pd.DataFrame([
        {"season": 2025, "week": 1, "pfr_player_id": f"r{i}", "game_type": "REG",
         "offense_snaps": 30 if did else 0, "defense_snaps": 0, "st_snaps": 0}
        for i, did in enumerate(played.values())
    ])
    players = pd.DataFrame([{"pfr_id": f"r{i}", "gsis_id": f"p{i}"} for i in range(110)])
    return injuries, snaps, players


def test_base_rates_measure_each_designation():
    table = rates_mod.build_table(*_history_frames())
    limited = rates_mod.probability(table, "Questionable", "LP")
    assert limited.sample == 60 and limited.basis == "status and practice"
    assert limited.probability == pytest.approx(2 / 3, abs=0.02)
    assert rates_mod.probability(table, "Out").probability == 0.0


def test_a_thin_cell_falls_back_to_the_status():
    table = rates_mod.build_table(*_history_frames())
    # Only ten Questionable-DNP observations: too few to stand alone.
    dnp = rates_mod.probability(table, "Questionable", "DNP")
    assert dnp.basis == "status" and dnp.sample == 70


def test_an_unknown_status_falls_back_to_overall():
    table = rates_mod.build_table(*_history_frames())
    assert rates_mod.probability(table, "Mystery").basis == "overall"
    assert rates_mod.probability(pd.DataFrame(), "Out") is None


# ---------------------------------------------------------------------------
# Injury read-out
# ---------------------------------------------------------------------------

def test_club_site_rows_keep_their_progression():
    reports = [{"club": "CLE", "rows": [
        {"player": "Parker Brailsford", "position": "C", "injury": "Thumb",
         "practice": [["Wed", "LP"], ["Thu", "LP"], ["Fri", "DNP"]],
         "game_status": "Questionable"}]}]
    (row,) = injuries_mod.from_club_site(reports)
    assert (row.team, row.unit, row.status) == ("CLE", "OL", "Questionable")
    assert row.practice_final == "DNP"


def test_the_weekly_file_reads_a_row_with_only_half_the_report():
    """The official report gives a player a game status with no practice
    participation listed, and the other way round. Both arrive from parquet as
    NaN, which is truthy: the row that read "Questionable" with nothing in the
    practice column stopped the closing build on 2026-09-20.
    """
    weekly = pd.DataFrame([
        {"team": "CLE", "full_name": "Noah Igbinoghene", "position": "CB",
         "gsis_id": "00-0036287", "report_status": "Questionable",
         "report_primary_injury": "Hand", "practice_status": None},
        {"team": "CLE", "full_name": "Elgton Jenkins", "position": "C",
         "gsis_id": "00-0035640", "report_status": None,
         "report_primary_injury": None,
         "practice_status": "Full Participation in Practice"},
    ])
    designated, practiced = injuries_mod.from_weekly_file(weekly)
    assert (designated.status, designated.injury) == ("Questionable", "Hand")
    assert designated.practice_final is None and designated.practice == []
    assert (practiced.status, practiced.injury) == (None, None)
    assert practiced.practice_final == "FP"
    assert (practiced.team, practiced.unit) == ("CLE", "OL")


def test_sources_merge_with_the_club_site_winning():
    club = injuries_mod.from_club_site([{"club": "CLE", "rows": [
        {"player": "A.J. Player", "position": "WR", "injury": "Knee",
         "practice": [["Fri", "LP"]], "game_status": "Questionable"}]}])
    espn = injuries_mod.from_espn([
        {"club": "CLE", "player": "AJ Player", "position": "WR", "espn_id": "99",
         "status": "Out", "body_part": "Knee", "return_date": "2026-09-27"},
        {"club": "CLE", "player": "Other Guy", "position": "LB", "espn_id": "7",
         "status": "Injured Reserve", "body_part": "Back"},
        {"club": "CLE", "player": "Healthy Guy", "status": "Active"},
    ])
    merged = injuries_mod.merge(club, espn)
    by_player = {r.player: r for r in merged}
    assert by_player["A.J. Player"].status == "Questionable"      # club site wins
    assert by_player["A.J. Player"].espn_id == "99"               # ESPN fills the gap
    assert "club site + ESPN" in by_player["A.J. Player"].source
    assert by_player["Other Guy"].unavailable
    assert "Healthy Guy" not in by_player                         # active is not an injury


# ---------------------------------------------------------------------------
# Unit availability
# ---------------------------------------------------------------------------

def test_availability_weights_by_snaps_and_measured_play_rates():
    shares = pd.DataFrame([
        {"player": "Starter WR", "unit": "WR", "share": 0.5},
        {"player": "Second WR", "unit": "WR", "share": 0.3},
        {"player": "Third WR", "unit": "WR", "share": 0.2},
        {"player": "Left Tackle", "unit": "OL", "share": 0.5},
        {"player": "Right Tackle", "unit": "OL", "share": 0.5},
    ])
    table = rates_mod.build_table(*_history_frames())
    hurt = [
        injuries_mod.PlayerInjury(team="CLE", player="Starter WR", status="Out"),
        injuries_mod.PlayerInjury(team="CLE", player="Third WR", status="Questionable",
                                  practice_final="LP"),
    ]
    health = {h.unit: h for h in unit_health.build(shares, hurt, table)}
    # WR: 0.5 * 0 + 0.3 * 1 + 0.2 * (2/3), over a total share of 1.
    assert health["WR"].availability == pytest.approx(0.3 + 0.2 * 2 / 3, abs=0.01)
    assert [p.player for p in health["WR"].missing] == ["Starter WR"]
    assert health["WR"].share_at_risk == pytest.approx(0.5 + 0.2 / 3, abs=0.01)
    # A unit with nobody hurt is whole.
    assert health["OL"].availability == 1.0
    assert health["OL"].players == []
    # A unit with no snaps at all has no figure, rather than a zero.
    assert health["ST"].availability is None


def test_a_player_who_has_left_the_club_carries_no_weight():
    """Before a club's first game its shares are last season's, so a departed
    star kept his old weight: Myles Garrett, on the Rams' 2026 roster, was
    still 20% of Cleveland's defensive line."""
    import pandas as pd

    from browns_report.metrics import depth

    shares = pd.DataFrame({
        "player": ["Myles Garrett", "Mason Graham", "Maliek Collins"],
        "pfr_player_id": ["GarrMy00", "GrahMa00", None],
        "position": ["DE", "DT", "DT"], "unit": ["DL", "DL", "DL"],
        "snaps": [800, 600, 500], "st_snaps": [0, 0, 0], "share": [0.4, 0.3, 0.3]})
    rosters = pd.DataFrame({
        "team": ["LA", "CLE", "CLE", "CLE"],
        "full_name": ["Myles Garrett", "Mason Graham", "Maliek Collins", "Cut Guy"],
        "pfr_id": ["GarrMy00", "GrahMa00", None, None],
        "status": ["ACT", "ACT", "RES", "CUT"]})
    kept = depth.current_players(shares, rosters, team="CLE")
    # Garrett left; Collins is on injured reserve, which is still the club's.
    assert list(kept["player"]) == ["Mason Graham", "Maliek Collins"]


def test_with_no_roster_nothing_is_dropped():
    import pandas as pd

    from browns_report.metrics import depth

    shares = pd.DataFrame({"player": ["A"], "pfr_player_id": [None], "position": ["DE"],
                           "unit": ["DL"], "snaps": [1], "st_snaps": [0], "share": [1.0]})
    assert len(depth.current_players(shares, pd.DataFrame(), team="CLE")) == 1
