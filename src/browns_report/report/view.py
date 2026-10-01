"""What the templates show, selected and labeled -- not computed.

Everything here reads finished figures from `TeamReportData` and arranges
them into rows: which metrics appear in which table, under which label, with
which glossary entry. The glossary text is built from the constants the
metrics use, so a definition cannot drift from the code that implements it.

Every page leads with traditional team stats and their rankings; expected
points and matchup expectations follow in their own "Advanced" section.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

import pandas as pd

from browns_report.insight import findings as findings_mod
from browns_report.metrics import blend, coaching, depth as depth_mod, plays, results, shrink
from browns_report.metrics import select_cards as cards_mod
from browns_report.metrics import injury_base_rates as rates_mod
# Aliased: `depth_rows` builds a local list called `players`.
from browns_report.metrics import players as player_metrics
from browns_report.metrics import matchups as matchups_mod
from browns_report.metrics.injuries import match_key
from browns_report.metrics.profile import DIRECTIONS, WindowProfile
from browns_report.metrics.units_map import UNIT_LABELS, UNITS, side_for_slot, slot_order
from browns_report.insight import projection as projection_contract
from browns_report.projections import backtest as backtest_mod
from browns_report.projections import simulation as sim_mod
from browns_report.projections import elo as elo_mod
from browns_report.projections import quarterbacks as qb_mod

WINDOW_LABELS = ("blend", "season", "prior")
ADVANCED = "Advanced: EPA and expected"


@dataclass(frozen=True)
class Cell:
    value: float | None
    rank: int | None
    teams: int


@dataclass
class Row:
    label: str
    glossary: str
    kind: str
    source: str
    metric: str
    direction: bool | None
    cells: dict[tuple[str, str], Cell] = field(default_factory=dict)
    league: dict[str, float | None] = field(default_factory=dict)


def _number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def _frame(window: WindowProfile, source: str) -> pd.DataFrame | None:
    return getattr(window, source, None)


def _cell(window: WindowProfile, source: str, team: str, metric: str) -> Cell:
    frame = _frame(window, source)
    if frame is None or frame.empty or team not in frame.index or metric not in frame.columns:
        return Cell(None, None, 0 if frame is None else len(frame))
    ranks = window.ranks.get(source)
    rank = None
    if ranks is not None and metric in ranks.columns and team in ranks.index:
        rank = _number(ranks.loc[team, metric])
    return Cell(_number(frame.loc[team, metric]), None if rank is None else int(rank), len(frame))


def _league(window: WindowProfile, source: str, metric: str) -> float | None:
    row = window.league.get(source)
    return None if row is None or metric not in row else _number(row[metric])


# (source frame, metric, label, format kind)
TEAM_STATS_GROUPS = (
    ("Scoring", (
        ("scoring", "points_per_game", "Points per game", "number"),
        ("scoring", "points_allowed_per_game", "Points allowed per game", "number"),
        ("scoring", "point_differential_per_game", "Point differential per game", "signed"),
        ("offense", "turnover_margin_per_game", "Turnover margin per game", "signed"),
        ("drives_offense", "time_of_possession_per_game", "Time of possession per game", "clock"),
    )),
    ("Total offense", (
        ("offense", "total_yards_per_game", "Total yards per game", "number"),
        ("offense", "yards_per_play", "Yards per play", "number2"),
        ("offense", "pass_yards_per_game", "Net passing yards per game", "number"),
        ("offense", "rush_yards_per_game", "Rushing yards per game", "number"),
        ("offense", "first_downs_per_game", "First downs per game", "number"),
        ("offense", "offensive_plays_per_game", "Plays per game", "number"),
        ("offense", "completion_rate", "Completion rate", "pct"),
        ("offense", "yards_per_attempt", "Yards per pass attempt", "number2"),
        ("offense", "yards_per_carry", "Yards per carry", "number2"),
        ("offense", "sacks_per_game", "Sacks allowed per game", "number"),
        ("offense", "giveaways_per_game", "Giveaways per game", "number"),
    )),
    ("Total defense", (
        ("defense", "total_yards_per_game", "Yards allowed per game", "number"),
        ("defense", "yards_per_play", "Yards per play allowed", "number2"),
        ("defense", "pass_yards_per_game", "Net passing yards allowed per game", "number"),
        ("defense", "rush_yards_per_game", "Rushing yards allowed per game", "number"),
        ("defense", "first_downs_per_game", "First downs allowed per game", "number"),
        ("defense", "completion_rate", "Completion rate allowed", "pct"),
        ("defense", "sacks_per_game", "Sacks per game", "number"),
        ("defense", "giveaways_per_game", "Takeaways per game", "number"),
    )),
    ("Third down and red zone", (
        ("offense", "third_down_rate", "Third-down conversion rate", "pct"),
        ("defense", "third_down_rate", "Third-down rate allowed", "pct"),
        ("offense", "fourth_down_rate", "Fourth-down conversion rate", "pct"),
        ("drives_offense", "red_zone_trips_per_game", "Red-zone trips per game", "number"),
        ("drives_offense", "red_zone_td_rate", "Red-zone touchdown rate", "pct"),
        ("drives_defense", "red_zone_td_rate", "Red-zone touchdown rate allowed", "pct"),
    )),
    ("Discipline and kicking", (
        ("coaching", "penalties_per_game", "Penalties per game", "number"),
        ("coaching", "penalty_yards_per_game", "Penalty yards per game", "number"),
        ("special_teams", "fg_rate", "Field-goal rate", "pct"),
        ("special_teams", "xp_rate", "Extra-point rate", "pct"),
        ("special_teams", "punt_inside20_rate", "Punts inside the 20", "pct"),
    )),
)

ADVANCED_GROUPS = (
    ("Offense efficiency", (
        ("offense", "epa_per_game", "Points added per game (EPA)", "signed"),
        ("offense", "epa_per_play", "EPA per play", "epa"),
        ("offense", "success_rate", "Success rate", "pct"),
        ("offense", "epa_per_dropback", "EPA per dropback", "epa"),
        ("offense", "epa_per_designed_run", "EPA per designed run", "epa"),
        ("offense", "explosive_pass_rate", "Explosive pass rate", "pct"),
        ("offense", "explosive_run_rate", "Explosive run rate", "pct"),
        ("offense", "sack_rate", "Sack rate", "pct"),
        ("offense", "hit_or_sack_rate", "Hit-or-sack rate", "pct"),
        ("offense", "interception_rate", "Interception rate", "pct"),
        ("offense", "cpoe", "CPOE", "points"),
        ("offense", "adot", "Average depth of target", "yards"),
    )),
    ("Offensive identity", (
        ("offense", "dropback_rate", "Dropback rate", "pct"),
        ("offense", "early_neutral_proe", "Early-down pass rate over expected", "points"),
        ("offense", "neutral_seconds_per_play", "Neutral tempo", "seconds"),
        ("coaching", "fourth_down_go_rate", "Fourth-down go rate", "pct"),
        ("coaching", "short_fourth_down_go_rate", "Go rate on 4th and 2 or less", "pct"),
    )),
    ("Defense efficiency (allowed)", (
        ("defense", "epa_per_game", "Points allowed per game above average (EPA)", "signed"),
        ("defense", "epa_per_play", "EPA per play", "epa"),
        ("defense", "success_rate", "Success rate", "pct"),
        ("defense", "epa_per_dropback", "EPA per dropback", "epa"),
        ("defense", "epa_per_designed_run", "EPA per designed run", "epa"),
        ("defense", "sack_rate", "Sack rate", "pct"),
        ("defense", "hit_or_sack_rate", "Hit-or-sack rate", "pct"),
        ("defense", "havoc_rate", "Havoc rate", "pct"),
        ("defense", "stuff_rate", "Stuff rate", "pct"),
        ("defense", "explosive_pass_rate", "Explosive pass rate", "pct"),
        ("defense", "interception_rate", "Interception rate", "pct"),
    )),
    ("Drives", (
        ("drives_offense", "points_per_drive", "Points per drive", "number2"),
        ("drives_offense", "touchdown_rate", "Touchdown rate", "pct"),
        ("drives_offense", "three_and_out_rate", "Three-and-out rate", "pct"),
        ("drives_offense", "turnover_rate", "Turnover rate", "pct"),
        ("drives_offense", "start_own_yardline", "Average start (own yard line)", "yards"),
        ("drives_defense", "points_per_drive", "Points per drive allowed", "number2"),
        ("drives_defense", "three_and_out_rate", "Three-and-outs forced", "pct"),
    )),
    ("Situational EPA", (
        ("offense", "two_minute_epa_per_play", "Two-minute EPA per play", "epa"),
        ("offense", "leading_epa_per_play", "EPA per play when leading", "epa"),
        ("offense", "trailing_epa_per_play", "EPA per play when trailing", "epa"),
    )),
    ("Special teams over average", (
        ("special_teams", "st_oa_per_game", "Special teams over average, per game", "epa2"),
    )),
)

PROFILE_SECTIONS = (("Team stats", TEAM_STATS_GROUPS), (ADVANCED, ADVANCED_GROUPS))

KEY_STATS = (
    ("scoring", "points_per_game", "Points per game", "number"),
    ("scoring", "points_allowed_per_game", "Points allowed per game", "number"),
    ("offense", "total_yards_per_game", "Total yards per game", "number"),
    ("defense", "total_yards_per_game", "Yards allowed per game", "number"),
    ("offense", "yards_per_play", "Yards per play", "number2"),
    ("defense", "yards_per_play", "Yards per play allowed", "number2"),
    ("offense", "third_down_rate", "Third-down conversion rate", "pct"),
    ("defense", "third_down_rate", "Third-down rate allowed", "pct"),
    ("drives_offense", "red_zone_td_rate", "Red-zone touchdown rate", "pct"),
    ("drives_defense", "red_zone_td_rate", "Red-zone touchdown rate allowed", "pct"),
    ("offense", "turnover_margin_per_game", "Turnover margin per game", "signed"),
)

SUMMARY_METRICS = (
    ("scoring", "points_per_game", "Points per game", "number"),
    ("scoring", "points_allowed_per_game", "Points allowed per game", "number"),
    ("offense", "total_yards_per_game", "Total yards per game", "number"),
    ("defense", "total_yards_per_game", "Yards allowed per game", "number"),
    ("offense", "turnover_margin_per_game", "Turnover margin per game", "signed"),
)

SPECIAL_TEAMS_ROWS = (
    ("special_teams", "st_oa_per_game", "Special teams over average, per game", "epa2"),
    ("special_teams", "fg_rate", "Field-goal rate", "pct"),
    ("special_teams", "xp_rate", "Extra-point rate", "pct"),
    ("special_teams", "punt_inside20_rate", "Punts inside the 20", "pct"),
)

# The phase table on the Special Teams page, as rows a finding can read. Each
# is already stated over league average per attempt, so a rank is meaningful.
SPECIAL_TEAMS_PHASES = (
    ("special_teams", "fg_epa_oa", "Field goals", "epa2"),
    ("special_teams", "xp_epa_oa", "Extra points", "epa2"),
    ("special_teams", "punt_epa_oa", "Punting", "epa2"),
    ("special_teams", "punt_return_epa_oa", "Punt returns", "epa2"),
    ("special_teams", "kick_return_epa_oa", "Kick returns", "epa2"),
    ("special_teams", "kick_coverage_epa_oa", "Kick coverage", "epa2"),
)

# Unit pages: the offense's figure beside the same figure for the defense.
UNIT_STATS = ("stats", "Team stats", (
    ("team", "total_yards_per_game", "Total yards per game", "number"),
    ("team", "yards_per_play", "Yards per play", "number2"),
    ("team", "pass_yards_per_game", "Net passing yards per game", "number"),
    ("team", "rush_yards_per_game", "Rushing yards per game", "number"),
    ("team", "first_downs_per_game", "First downs per game", "number"),
    ("team", "completion_rate", "Completion rate", "pct"),
    ("team", "yards_per_attempt", "Yards per pass attempt", "number2"),
    ("team", "yards_per_carry", "Yards per carry", "number2"),
    ("team", "third_down_rate", "Third-down conversion rate", "pct"),
    ("drives", "red_zone_td_rate", "Red-zone touchdown rate", "pct"),
    ("team", "sacks_per_game", "Sacks per game", "number"),
    ("team", "giveaways_per_game", "Turnovers per game", "number"),
))

UNIT_SECTIONS: tuple[tuple[str, str, tuple[tuple[str, str, str, str], ...]], ...] = (
    ("pass", "Passing game", (
        ("team", "epa_per_dropback", "EPA per dropback", "epa"),
        ("team", "dropback_success_rate", "Dropback success rate", "pct"),
        ("team", "explosive_pass_rate", "Explosive pass rate", "pct"),
        ("team", "cpoe", "CPOE", "points"),
        ("team", "adot", "Average depth of target", "yards"),
        ("team", "interception_rate", "Interception rate", "pct"),
    )),
    ("protection", "Protection vs. pass rush", (
        ("team", "sack_rate", "Sack rate", "pct"),
        ("team", "hit_or_sack_rate", "Hit-or-sack rate", "pct"),
    )),
    ("run", "Running game", (
        ("team", "epa_per_designed_run", "EPA per designed run", "epa"),
        ("team", "run_success_rate", "Run success rate", "pct"),
        ("team", "yards_per_designed_run", "Yards per designed run", "yards"),
        ("team", "stuff_rate", "Stuff rate", "pct"),
        ("team", "explosive_run_rate", "Explosive run rate", "pct"),
    )),
    ("situations", "Situations and drives", (
        ("team", "two_minute_epa_per_play", "Two-minute EPA per play", "epa"),
        ("drives", "points_per_drive", "Points per drive", "number2"),
        ("drives", "three_and_out_rate", "Three-and-out rate", "pct"),
    )),
)


def profile_rows(windows: dict[str, WindowProfile], teams: tuple[str, str],
                 groups) -> list[tuple[str, list[Row]]]:
    out = []
    for group, specs in groups:
        rows = []
        for source, metric, label, kind in specs:
            row = Row(label=label, glossary=metric, kind=kind, source=source, metric=metric,
                      direction=DIRECTIONS.get(metric))
            for window_label in WINDOW_LABELS:
                window = windows[window_label]
                row.league[window_label] = _league(window, source, metric)
                for team in teams:
                    row.cells[(window_label, team)] = _cell(window, source, team, metric)
            rows.append(row)
        out.append((group, rows))
    return out


def rows_for(windows, teams, specs) -> list[Row]:
    return profile_rows(windows, teams, (("", specs),))[0][1]


def profile_sections(windows: dict[str, WindowProfile], teams: tuple[str, str]):
    return [(title, profile_rows(windows, teams, groups)) for title, groups in PROFILE_SECTIONS]


@dataclass
class UnitRow:
    label: str
    glossary: str
    kind: str
    metric: str
    direction: bool | None
    offense: dict[str, Cell] = field(default_factory=dict)   # window -> cell
    defense: dict[str, Cell] = field(default_factory=dict)
    league: dict[str, float | None] = field(default_factory=dict)


def unit_rows(windows: dict[str, WindowProfile], offense_team: str, defense_team: str,
              sections=UNIT_SECTIONS) -> list[tuple[str, str, list[UnitRow]]]:
    out = []
    for key, title, specs in sections:
        rows = []
        for unit, metric, label, kind in specs:
            offense_source = "drives_offense" if unit == "drives" else "offense"
            defense_source = "drives_defense" if unit == "drives" else "defense"
            row = UnitRow(label=label, glossary=metric, kind=kind, metric=metric,
                          direction=DIRECTIONS.get(metric))
            for window_label in WINDOW_LABELS:
                window = windows[window_label]
                row.offense[window_label] = _cell(window, offense_source, offense_team, metric)
                row.defense[window_label] = _cell(window, defense_source, defense_team, metric)
                row.league[window_label] = _league(window, offense_source, metric)
            rows.append(row)
        out.append((key, title, rows))
    return out


def keys_for(*spec_lists: Iterable[tuple]) -> list[str]:
    """Glossary keys for a page, in first-seen order, from row specs."""
    seen: list[str] = []
    for specs in spec_lists:
        for spec in specs:
            metric = spec[1]
            if metric not in seen:
                seen.append(metric)
    return seen


# Player tables: which figures each position group shows, in order.
# (column key, label, format kind, source) where source is "rate" (computed
# from play rows), "published" (nflverse counting stats) or "ngs".
# Each table leads with the counting line anyone knows, then the rates, each
# carrying its rank among position peers. (key, label, format, source)
PLAYER_TABLES = (
    {"key": "QB", "title": "Quarterbacks", "role": "passing",
     "counting": (("completions", "Cmp", "integer", "published"),
                  ("attempts", "Att", "integer", "published"),
                  ("passing_yards", "Yds", "integer", "published"),
                  ("passing_tds", "TD", "integer", "published"),
                  ("passing_interceptions", "INT", "integer", "published"),
                  ("sacks_suffered", "Sacked", "integer", "published")),
     "rates": (("epa_per_dropback", "EPA per dropback", "epa", "rate"),
               ("completion_rate", "Comp %", "pct", "rate"),
               ("yards_per_attempt", "Yards per attempt", "number2", "rate"),
               ("cpoe", "CPOE", "points", "rate"),
               ("adot", "aDOT", "yards", "rate"),
               ("sack_rate", "Sack rate", "pct", "rate"),
               ("avg_time_to_throw", "Time to throw", "number2", "ngs"))},
    {"key": "RB", "title": "Backfield", "role": "rushing",
     "counting": (("carries", "Att", "integer", "published"),
                  ("rushing_yards", "Yds", "integer", "published"),
                  ("rushing_tds", "TD", "integer", "published"),
                  ("receptions", "Rec", "integer", "published"),
                  ("receiving_yards", "Rec yds", "integer", "published"),
                  ("receiving_tds", "Rec TD", "integer", "published")),
     "rates": (("yards_per_carry", "Yards per carry", "number2", "rate"),
               ("epa_per_designed_run", "EPA per run", "epa", "rate"),
               ("run_success_rate", "Success rate", "pct", "rate"),
               ("stuff_rate", "Stuffed", "pct", "rate"),
               ("explosive_run_rate", "Explosive", "pct", "rate"),
               ("efficiency", "NGS efficiency", "number2", "ngs"))},
    {"key": "WR", "title": "Receivers and tight ends", "role": "receiving",
     "counting": (("receptions", "Rec", "integer", "published"),
                  ("targets", "Tgt", "integer", "published"),
                  ("receiving_yards", "Yds", "integer", "published"),
                  ("receiving_tds", "TD", "integer", "published")),
     "rates": (("epa_per_target", "EPA per target", "epa", "rate"),
               ("catch_rate", "Catch rate", "pct", "rate"),
               ("yards_per_target", "Yards per target", "number2", "rate"),
               ("target_share", "Target share", "pct", "rate"),
               ("adot", "aDOT", "yards", "rate"),
               ("yac_per_reception", "YAC per catch", "number2", "rate"),
               ("wopr", "WOPR", "number2", "rate"),
               ("avg_separation", "Separation", "number2", "ngs"))},
    {"key": "OL", "title": "Offensive line", "role": None,
     "counting": (("share", "Share of snaps", "pct", "card"),),
     "rates": ()},
    {"key": "DL", "title": "Front seven", "role": None,
     "counting": (("tackles", "Tkl", "integer", "published"),
                  ("def_tackles_for_loss", "TFL", "integer", "published"),
                  ("def_sacks", "Sacks", "number", "published"),
                  ("def_qb_hits", "QB hits", "integer", "published"),
                  ("def_fumbles_forced", "FF", "integer", "published"),
                  ("def_pass_defended", "PD", "integer", "published")),
     "rates": (("share", "Share of snaps", "pct", "card"),)},
    {"key": "CB", "title": "Secondary", "role": None,
     "counting": (("tackles", "Tkl", "integer", "published"),
                  ("def_interceptions", "INT", "integer", "published"),
                  ("def_pass_defended", "PD", "integer", "published"),
                  ("def_tackles_for_loss", "TFL", "integer", "published"),
                  ("def_fumbles_forced", "FF", "integer", "published")),
     "rates": (("share", "Share of snaps", "pct", "card"),)},
    {"key": "ST", "title": "Specialists", "role": None,
     "counting": (("fg_made", "FG", "integer", "published"),
                  ("fg_att", "FGA", "integer", "published"),
                  ("fg_long", "Long", "integer", "published"),
                  ("pat_made", "XP", "integer", "published"),
                  ("pt_att", "Punts", "integer", "published"),
                  ("pt_net_yards", "Net yds", "integer", "published"),
                  ("pt_inside_20", "In 20", "integer", "published")),
     "rates": ()},
)

# What a column is called where there is no room for its name. A header sets
# its column's width, and "Yards per carry" alone held 114px of a 375px screen.
# Only the columns a phone still shows need one; anything missing keeps its
# full name.
SHORT_LABELS = {
    "EPA per dropback": "EPA/db",
    "EPA per run": "EPA/rn",
    "EPA per target": "EPA/tgt",
    "Yards per carry": "Y/car",
    "Yards per attempt": "Yds/att",
    "Yards per target": "Yds/tgt",
    "Catch rate": "Catch%",
    "Completion rate": "Comp%",
    "Success rate": "Success",
    "Worth vs average": "Worth",
    "Practice": "Prac",
    "Injury": "Inj",
    "Injured Reserve": "IR",
    "Questionable": "Ques",
    "Doubtful": "Doubt",
    "Snaps at risk": "At risk",
    "Rec yds": "RecY",
    "Rec TD": "RecT",
    "QB hits": "QBH",
    "Sacked": "Sk",
    "Net yds": "NetYd",
    "In 20": "In20",
    "Share of snaps": "Snaps",
    "Time to throw": "TTT",
    "NGS efficiency": "NGS eff",
    "YAC per catch": "YAC",
    "Explosive": "Expl",
    "Stuffed": "Stuff",
}


def short_label(label: str) -> str:
    return SHORT_LABELS.get(label, label)


# Units folded into one table.
TABLE_UNITS = {"QB": ("QB",), "RB": ("RB",), "WR": ("WR", "TE"), "OL": ("OL",),
               "DL": ("DL", "LB"), "CB": ("CB", "S"), "ST": ("ST",)}

NGS_ROLE_FRAME = {"passing": "passing", "rushing": "rushing", "receiving": "receiving"}

# A counting total prints its rank only this high or better. Every total
# carrying one buries the reader: a backup's zero tackles ranked "117th of
# 188" told nobody anything. A top-ten figure is worth saying out loud.
NOTABLE_COUNT_RANK = 10


def counts_as_notable(rank: Any, value: Any = None) -> bool:
    """Whether a counting total's rank is worth printing beside it.

    A total of zero never earns one, however high it lands. One game in, most
    of the league is tied on zero sacks or zero interceptions, and a tie that
    large reaches inside the top ten -- which is how "0 sacks, 10th" and
    "0 receptions, 8th" got onto the page. Rank alone cannot filter that.
    """
    number = _number(rank)
    if number is None or int(number) > NOTABLE_COUNT_RANK:
        return False
    amount = _number(value)
    return amount is not None and amount > 0


def _player_lookup(frame: pd.DataFrame | None, key: str) -> dict[str, dict[str, Any]]:
    if frame is None or frame.empty or key not in frame.columns:
        return {}
    return {str(row[key]): row for _, row in frame.iterrows()}


def player_tables(data, club: str, window: str = "season") -> list[dict[str, Any]]:
    """One table per position group for a club's card set.

    Cards decide who appears; the figures come from whichever layer carries
    them. A figure no source has is a dash, not a zero -- PFR's charting and
    Next Gen Stats both cover only part of the league in any given week.
    """
    cards = list(data.cards.get(club, []))
    tables = []
    for spec in PLAYER_TABLES:
        key, role = spec["key"], spec["role"]
        group = [c for c in cards if c.unit in TABLE_UNITS[key]]
        if not group:
            continue
        rates = data.player_rates.get((club, role, window)) if role else None
        by_rate = _player_lookup(rates, "player_id")
        by_published = _player_lookup(data.player_published.get((club, window)), "player_id")
        ngs = data.player_ngs.get((NGS_ROLE_FRAME.get(role or ""), window)) if role else None
        by_ngs = _player_lookup(ngs, "player_gsis_id")
        rate_ranks = _player_lookup(data.player_rank.get((role, window)), "player_id") if role else {}
        count_ranks = _player_lookup(data.player_count_rank.get(window), "player_id")
        percentiles = _player_lookup(data.player_pct.get((role, window)), "player_id") if role else {}

        columns = list(spec["counting"]) + list(spec["rates"])
        counting_keys = {column for column, *_ in spec["counting"]}
        # The headline is the figure the percentile is computed on, and the
        # written notes need its key, not just its label -- reaching for
        # `columns[1]` guessed wrong once the counting columns moved in front.
        headline_spec = spec["rates"][0] if spec["rates"] else spec["counting"][0]
        headline, headline_label, headline_kind = headline_spec[:3]
        rows = []
        for card in group:
            sources = {"rate": by_rate.get(str(card.gsis_id)),
                       "published": by_published.get(str(card.gsis_id)),
                       "ngs": by_ngs.get(str(card.gsis_id))}
            ranks = {"rate": rate_ranks.get(str(card.gsis_id)),
                     "published": count_ranks.get(str(card.gsis_id))}
            values: dict[str, Any] = {}
            cells: dict[str, dict[str, Any]] = {}
            for column, _, kind, source in columns:
                if source == "card":
                    value = card.share
                else:
                    row = sources.get(source)
                    value = None if row is None or column not in row else row[column]
                values[column] = value
                rank_row = ranks.get(source)
                rank = None if rank_row is None else rank_row.get(f"{column}_rank")
                of = None if rank_row is None else rank_row.get(f"{column}_of")
                if column in counting_keys and not counts_as_notable(rank, value):
                    rank = of = None
                cells[column] = {
                    "value": value, "kind": kind,
                    "rank": None if _number(rank) is None else int(rank),
                    "of": None if _number(of) is None else int(of),
                }
            pct_row = percentiles.get(str(card.gsis_id))
            rows.append({
                "player": card.player, "status": card.status, "elevated": card.elevated,
                "unit": card.unit, "values": values, "cells": cells,
                # What share of his unit's snaps he takes: a card exists to
                # explain a unit's number, and that is the part a note needs.
                "share": card.share,
                "percentile": None if pct_row is None else pct_row.get(f"{headline}_pct"),
            })
        tables.append({"key": key, "title": spec["title"], "columns": columns,
                       "counting": spec["counting"], "rates": spec["rates"],
                       "rows": rows, "headline": headline_label,
                       "headline_key": headline, "headline_kind": headline_kind})
    return tables


def health_rows(unit_health: dict[str, list], teams: tuple[str, str]) -> list[dict[str, Any]]:
    """Unit availability for both teams, one row per unit."""
    by_team = {team: {h.unit: h for h in unit_health.get(team, [])} for team in teams}
    units = [u for u in UNITS
             if any(by_team[team].get(u) and by_team[team][u].availability is not None
                    for team in teams)]
    rows = []
    for unit in units:
        row: dict[str, Any] = {"unit": unit, "label": UNIT_LABELS[unit], "teams": {}}
        for team in teams:
            health = by_team[team].get(unit)
            row["teams"][team] = {
                "availability": None if health is None else health.availability,
                "at_risk": 0.0 if health is None else health.share_at_risk,
                "missing": [] if health is None else health.missing,
                "doubtful": [] if health is None else health.doubtful,
            }
        rows.append(row)
    return rows


def depth_rows(listed: pd.DataFrame, shares: pd.DataFrame, moves: pd.DataFrame,
               injuries: list) -> list[dict[str, Any]]:
    """The chart as one row per slot, players in rank order with what is known
    about each: snap share, injury status, and any movement this week."""
    if listed is None or listed.empty:
        return []
    share_by_player = ({} if shares is None or shares.empty
                       else shares.set_index("player")["share"].to_dict())
    change_by_player = ({} if moves is None or moves.empty
                        else moves.set_index("player")["change"].to_dict())
    status_by_key = {match_key(row.player): row for row in injuries or []}

    rows = []
    for (unit, slot), group in listed.groupby(["unit", "slot"], sort=False):
        players = []
        by_rank: dict[int, dict[str, Any]] = {}
        for row in group.sort_values("rank").itertuples():
            injury = status_by_key.get(match_key(row.player))
            rank = int(row.rank) if pd.notna(row.rank) else None
            player = {
                "name": row.player, "rank": rank,
                "share": share_by_player.get(row.player),
                "status": None if injury is None else injury.status,
                "practice": None if injury is None else injury.practice_final,
                "change": change_by_player.get(row.player),
            }
            players.append(player)
            if rank is not None and rank not in by_rank:
                by_rank[rank] = player
        rows.append({"unit": unit, "label": UNIT_LABELS.get(unit, unit),
                     "slot": slot, "slot_name": group["slot_name"].iloc[0],
                     "side": side_for_slot(slot), "players": players, "by_rank": by_rank})
    return sorted(rows, key=lambda r: slot_order(r["slot"]))


def grid_cell(frame: pd.DataFrame, depth: str, direction: str) -> dict[str, Any]:
    """One cell of a pass grid as a plain dict, for the template.

    Jinja cannot express pandas' boolean selection, and the template should
    not be doing frame logic anyway.
    """
    rows = frame[(frame["depth"] == depth) & (frame["direction"] == direction)]
    if rows.empty:
        return {"attempts": 0, "completions": 0, "epa_per_attempt": None, "completion_rate": None}
    return rows.iloc[0].to_dict()


def games_played(windows: dict[str, WindowProfile], team: str) -> dict[str, int]:
    return {label: len(windows[label].games.get(team, [])) for label in ("season", "prior")}


def provenance_rows(bundle, extra: Iterable[dict] = ()) -> list[dict[str, Any]]:
    """Every source behind the page, once each.

    `extra` holds corpus manifests read after the bundle was built -- the
    projection walks eighteen seasons of play-by-play the bundle never carries,
    and those files belong in the audit as much as anything the tables use.
    """
    rows = []
    seen: set[tuple[str, str]] = set()
    items = list(bundle.provenance()) + [{"kind": "corpus", **row} for row in extra]
    for item in items:
        key = (str(item.get("url", "")), str(item.get("sha256", "")))
        if key in seen:
            continue
        seen.add(key)
        kind = item.get("kind", "")
        if kind == "corpus":
            what = f"{item.get('dataset')}" + (f" {item['season']}" if item.get("season") else "")
        elif kind.startswith("snapshot"):
            what = f"{kind.split(':', 1)[1]} snapshot {item.get('snapshot', '')}"
        else:
            what = item.get("source", "")
        rows.append({
            "what": what, "url": item.get("url", ""), "fetched_at": item.get("fetched_at"),
            "bytes": item.get("byte_count"), "sha256": item.get("sha256", ""),
            "status": item.get("http_status"),
        })
    return sorted(rows, key=lambda r: (r["what"], r["url"]))


def page_glossary_keys() -> dict[str, list[str]]:
    """Which definitions each page shows, keyed by the name the template uses.

    Built here rather than inline in the renderer so a test can check every
    key against `glossary()`. A key with no entry renders as nothing at all,
    which is the quietest way for a definition to go missing.
    """
    return {
        "match_keys": ["weighted", "shrunk", *keys_for(KEY_STATS), "matchup", "worth",
                       *[spec.metric for spec in matchups_mod.UNIT_MATCHUPS],
                       "st_oa_per_game", "pythagorean", "rank", "notes", "projection"],
        "profile_keys": ["weighted", "shrunk",
                         *keys_for(*[specs for _, groups in PROFILE_SECTIONS
                                     for _, specs in groups]),
                         "rank", "notes", "contrast"],
        "unit_keys": ["weighted", "shrunk",
                      *keys_for(UNIT_STATS[2],
                                *[specs for _, _, specs in UNIT_SECTIONS]),
                      "matchup", "worth", "pass_grid", "run_lanes", "rank", "notes"],
        "st_keys": ["weighted", *keys_for(SPECIAL_TEAMS_ROWS), "rank", "notes"],
        "health_keys": ["unit_health", "play_rate", "depth_movement",
                        "depth_vs_usage", "notes"],
        "player_keys": ["cards", "player_sources", "percentile", "notes"],
        "proj_keys": ["projection", "margin_elo", "qb_rating", "key_numbers", "backtest",
                      "disagreement", "player_projection", "anytime_td"],
        "bet_keys": ["break_even", "book_belief", "closing_line_value", "graded_lines",
                     "odds_credits"],
    }


def glossary() -> dict[str, str]:
    """Definitions keyed by metric, quoting the constants that implement them."""
    lo, hi = plays.NEUTRAL_WP
    return {
        "shrunk": f"Before anything else, each season's rate is pulled toward that season's league "
                  f"average in proportion to its own sample: w x the team's rate + (1 - w) x league, "
                  f"with w = n / (n + k) for that metric's attempts n and its stabilization constant k "
                  f"({shrink.STABILIZERS['red_zone_td_rate'].k:g} red-zone trips, "
                  f"{shrink.STABILIZERS['epa_per_dropback'].k:g} dropbacks, "
                  f"{shrink.STABILIZERS['points_per_game'].k:g} games for per-game figures). The "
                  f"constants are light on purpose: they stop two red-zone trips from ranking a team "
                  f"last, not a genuine weakness from showing. The raw per-season columns are not "
                  f"shrunk.",
        "weighted": f"Mainly this season, supplemented by last: (1 - s) x this season's rate + s x last "
                    f"season's, each season's rate computed from its own summed plays. s is "
                    f"{blend.PRIOR_SHARE_AFTER_FIRST_GAME:.0%} after a team's first game and shrinks "
                    f"evenly to zero by game {blend.PRIOR_FADE_GAMES}; before a team's first game it is "
                    f"100%. A metric with no value this season (no red-zone trips yet) uses last "
                    f"season's. League figures are weighted with the median games played. Totals, pass "
                    f"grids and run lanes are never weighted. Each season's rate is shrunk by its "
                    f"sample first -- see Shrunk.",
        "points_per_game": "Points scored per game, from final scores.",
        "points_allowed_per_game": "Points allowed per game, from final scores.",
        "point_differential_per_game": "Points scored minus points allowed, per game.",
        "turnover_margin_per_game": "Takeaways minus giveaways, per game. Giveaways are interceptions "
                                    "thrown and fumbles lost on offensive plays; takeaways are the same "
                                    "recorded against the team's defense.",
        "time_of_possession_per_game": "Minutes and seconds of possession per game, summed from the "
                                       "drive clocks nflfastR records.",
        "total_yards_per_game": "Net passing yards plus rushing yards per game. Plays wiped out by "
                                "penalty gain no yards; two-point tries are excluded.",
        "yards_per_play": "Total yards per offensive play (pass attempts, sacks and rushes).",
        "pass_yards_per_game": "Net passing yards per game: yards on completions minus yards lost "
                               "on sacks.",
        "rush_yards_per_game": "Rushing yards per game, scrambles and kneels included, as the league "
                               "counts them.",
        "first_downs_per_game": "First downs by pass, rush or penalty, per game.",
        "offensive_plays_per_game": "Pass attempts, sacks and rushes per game.",
        "yards_per_attempt": "Passing yards on completions per pass attempt (sacks excluded).",
        "yards_per_carry": "Rushing yards per rush, scrambles and kneels included.",
        "sacks_per_game": "Sacks per game: taken by an offense, made by a defense.",
        "giveaways_per_game": "Interceptions thrown plus fumbles lost on offensive plays, per game. "
                              "For a defense, the same forced: takeaways.",
        "red_zone_trips_per_game": "Drives reaching the opponent's 20, per game.",
        "epa_per_game": "Expected points added per game: the same measure as EPA per play, totalled "
                        "over a game instead of divided by plays. An offense at +5 adds five points a "
                        "game more than an average offense would against the same opponents; for a "
                        "defense, positive means it allows that much more than average.",
        "worth": "What a matchup gap is worth: the gap from league average times that unit's plays per "
                 "game, in points per game. Rate matchups (third down, red zone) show the gap in "
                 "percentage points instead, since a rate already reads plainly.",
        "epa_per_play": "Expected points added per scrimmage play, from nflfastR's model. A scrimmage "
                        "play is any pass or designed run with an EPA value, excluding two-point tries, "
                        "kneels and spikes; plays wiped out by penalty count, carrying the penalty's cost.",
        "success_rate": "Share of scrimmage plays with positive EPA.",
        "epa_per_dropback": "EPA per dropback. Dropbacks include pass attempts, sacks and scrambles.",
        "dropback_success_rate": "Share of dropbacks with positive EPA.",
        "epa_per_designed_run": "EPA per designed run. Scrambles are dropbacks, not runs.",
        "run_success_rate": "Share of designed runs with positive EPA.",
        "yards_per_designed_run": "Yards gained per designed run.",
        "explosive_pass_rate": f"Share of dropbacks gaining {plays.EXPLOSIVE_PASS_YARDS} yards or more.",
        "explosive_run_rate": f"Share of designed runs gaining {plays.EXPLOSIVE_RUN_YARDS} yards or more.",
        "stuff_rate": "Share of designed runs gaining zero yards or fewer.",
        "sack_rate": "Sacks per dropback.",
        "hit_or_sack_rate": "Dropbacks on which the quarterback was hit or sacked. The free play-by-play "
                            "has no pressure charting, so this is the pressure measure available.",
        "interception_rate": "Interceptions per pass attempt.",
        "completion_rate": "Completions per pass attempt (sacks excluded).",
        "cpoe": "Completion percentage over expected, in percentage points: how often passes were "
                "completed compared with nflfastR's model of how hard each throw was.",
        "adot": "Average depth of target: air yards per pass attempt.",
        "dropback_rate": "Share of scrimmage plays that were dropbacks. Neutral: no good direction.",
        "early_neutral_proe": f"Pass rate over expected on first and second down with win probability "
                              f"between {lo:.0%} and {hi:.0%} and more than two minutes left in the half, "
                              f"in percentage points. Positive means passing more than the situation "
                              f"predicts.",
        "neutral_seconds_per_play": f"Game-clock seconds between snaps on the same drive in neutral "
                                    f"situations; gaps over {plays.MAX_PACE_GAP_SECONDS} seconds "
                                    f"include a stoppage and are left out. Clock stoppages shorten "
                                    f"gaps, so compare teams rather than reading real seconds.",
        "havoc_rate": "Share of scrimmage plays with a tackle for loss, sack, interception, pass "
                      "defensed or forced fumble.",
        "points_per_drive": "Points scored on a drive: the change in the offense's score from its first "
                            "play to its last, so a touchdown and extra point is 7 and a pick-six is 0.",
        "touchdown_rate": "Share of drives ending in a touchdown.",
        "three_and_out_rate": "Share of drives ending in a punt with no first down.",
        "turnover_rate": "Share of drives ending in an interception or lost fumble.",
        "start_own_yardline": "Average starting field position, as the offense's own yard line.",
        "red_zone_td_rate": "Share of drives reaching the opponent's 20 that ended in a touchdown.",
        "third_down_rate": "Third downs converted per third down played.",
        "fourth_down_rate": "Fourth downs converted per fourth-down attempt.",
        "two_minute_epa_per_play": "EPA per play with two minutes or less left in a half.",
        "leading_epa_per_play": "EPA per play while ahead on the scoreboard.",
        "trailing_epa_per_play": "EPA per play while behind on the scoreboard.",
        "penalties_per_game": "Accepted penalties charged to the team, per game.",
        "penalty_yards_per_game": "Yards from accepted penalties charged to the team, per game.",
        "fourth_down_go_rate": "Share of fourth-down decisions (go, punt or field-goal try) that were "
                               "a go. Decisions as made, not judged against a model.",
        "short_fourth_down_go_rate": f"The same on fourth and {coaching.SHORT_YARDS} or fewer.",
        "st_oa_per_game": "Special-teams EPA over league average, per game: each phase (field goals, "
                          "extra points, punts, punt returns, kickoffs received and covered) minus the "
                          "team's attempts times the league's EPA per attempt. Raw special-teams EPA "
                          "has a nonzero league baseline and rewards volume; this does not.",
        "fg_rate": "Field goals made per attempt.",
        "xp_rate": "Extra points made per attempt.",
        "punt_inside20_rate": "Punts downed or fair-caught inside the opponent's 20, per punt.",
        "pythagorean": f"Expected win share from points scored (PF) and allowed (PA): "
                       f"PF^{results.PYTHAGOREAN_EXPONENT} / (PF^{results.PYTHAGOREAN_EXPONENT} + "
                       f"PA^{results.PYTHAGOREAN_EXPONENT}). Luck is actual wins minus expected.",
        "unit_health": "How much of a unit is likely to play: each player weighted by the share of "
                       "his unit's snaps he has been taking, times how often a player with his "
                       "designation actually plays. A unit missing a backup barely moves; one missing "
                       "a player who takes most of its snaps drops hard. Snap shares come from this "
                       "season once it has games, last season before that.",
        "play_rate": f"Measured, not assumed: the share of players with a designation who took a snap, "
                     f"from the official injury reports joined to snap counts over the "
                     f"{rates_mod.DEFAULT_HISTORY_SEASONS} previous seasons. Out is zero, Doubtful "
                     f"under one percent, Questionable about two thirds and higher when he practiced "
                     f"fully. A thin cell falls back to the status alone; every figure carries its "
                     f"sample.",
        "cards": f"Who gets a table: about fifteen on offense and fifteen on defense, plus the "
                 f"kicker and punter. A player taking at least "
                 f"{cards_mod.USAGE_THRESHOLD:.0%} of his unit's snaps is in on usage alone. "
                 f"The club's chart then fills what is left, in the order those players actually "
                 f"play rather than in the order the chart lists them -- Cleveland's chart carries "
                 f"a fullback at his own slot and a running back who has not taken a snap, so both "
                 f"slot order and rank order hand the card to a man who does not carry the ball. "
                 f"Rank breaks ties only among players with no snaps at all. Anyone ruled out is "
                 f"dropped and his replacement marked elevated.",
        "player_sources": "Efficiency figures are computed from the play rows and summed before they "
                          "are divided. Tackles, sacks, passes defensed and kicking are counting stats "
                          "as nflverse publishes them, because the play columns this report carries do "
                          "not name every tackler. Next Gen Stats figures (time to throw, separation, "
                          "rushing efficiency) are shown as published and only exist for players who "
                          "met NGS's own qualifier, so a dash means not published rather than zero.",
        "percentile": f"Where the player sits among everyone at his position who cleared the workload "
                      f"minimum, on the table's headline figure. The minimum scales with games played "
                      f"-- {player_metrics.QUALIFIERS['passing'][1]:g} dropbacks, "
                      f"{player_metrics.QUALIFIERS['rushing'][1]:g} carries or "
                      f"{player_metrics.QUALIFIERS['receiving'][1]:g} targets per game, and never "
                      f"below {player_metrics.QUALIFIERS['passing'][2]:g}, "
                      f"{player_metrics.QUALIFIERS['rushing'][2]:g} and "
                      f"{player_metrics.QUALIFIERS['receiving'][2]:g} -- because a season-sized bar "
                      f"ranks almost nobody in September. Below it a player is not ranked at all.",
        "depth_movement": "What changed on the club's own depth chart since a week earlier: promoted, "
                          "demoted, new to the chart or removed from it.",
        "depth_vs_usage": f"Where the chart and the snaps disagree, measured against the unit "
                          f"rather than against a fixed bar. A share here is of the unit's own "
                          f"snaps, so what a starter's workload looks like depends on how many "
                          f"players the unit carries: a quarterback takes almost all of his unit's "
                          f"snaps while a cornerback in a four-man room takes about a third of his "
                          f"and still plays every down. So a listed starter is flagged when he "
                          f"works below {depth_mod.RELATIVE_STARTER:.0%} of what the busiest "
                          f"player in his own unit does, and a player who is not listed first "
                          f"anywhere is flagged when he out-snaps every listed starter in his "
                          f"unit. Clubs publish depth charts and let them drift; snaps are what "
                          f"happened. A player the injury report has ruled out or called doubtful "
                          f"is left alone -- his snaps are light for a reason already given.",
        "notes": f"The written notes are assembled from figures already on the page, never "
                 f"generated -- every rank and rate in a sentence is the one printed beside it. "
                 f"A figure is remarked on only when it sits within {findings_mod.RANK_EDGE} of "
                 f"either end of the league, and each subject keeps at most "
                 f"{findings_mod.BUDGET['team']} of them: with forty metrics per team something "
                 f"always looks remarkable, so reporting the most extreme reports noise. The "
                 f"wording varies so a page does not read like a form letter; the claim does not. "
                 f"Variety comes from the phrasings in a band, the shape of the sentence, and a "
                 f"ledger of what the page has already said, so the report works through its whole "
                 f"vocabulary before repeating any of it -- and still renders identically twice.",
        "contrast": f"A club's best figure set against its worst, which is usually the shape "
                    f"of a team: it moves the ball and cannot finish, or it goes for it on fourth "
                    f"down because it has to. Both halves have to be findings in their own right -- "
                    f"within {findings_mod.RANK_EDGE} of an end of the league -- so a contrast can "
                    f"never be manufactured out of middling figures, and whatever a contrast has "
                    f"already said is left out of the notes under the tables below it.",
        "margin_elo": (
            f"Team strength in points, walked forward through every game since 1999. The rating gap "
            f"plus home field is the projected margin, and each result moves both teams by "
            f"{elo_mod.EloParams().k:g} of the error, with a blowout counted only up to "
            f"{elo_mod.EloParams().cap:g} points. {elo_mod.EloParams().carry:.0%} of a rating survives "
            f"an offseason. Home field is not a constant: it fell from about three points in the "
            f"early 2000s to about one in 2018-21, so it is estimated each season from the previous "
            f"{elo_mod.EloParams().hfa_seasons} seasons' home games."),
        "qb_rating": (
            f"Each quarterback's EPA per dropback above league, built from every dropback he has "
            f"taken, with older games fading. A rating starts from what quarterbacks with his "
            f"experience have done -- a career first start runs "
            f"{qb_mod.EXPERIENCE_PRIOR[0][1]:+.3f} below league -- and earns its way off that "
            f"prior over about {qb_mod.QuarterbackParams().prior_dropbacks:g} dropbacks. The "
            f"projection uses each starter against his team's usual quarterback, because team "
            f"strength already prices the usual starter in, and the two starters against each "
            f"other. Held out, this was the largest single gain in the model."),
        "key_numbers": (
            "How often a game lands on each exact margin. NFL margins are not normal: a game is "
            "decided by exactly 3 points about 15% of the time where a normal curve says about 5%, "
            "and 7 about 9% against 5%. The distribution is a smooth curve around the projection "
            f"reweighted per margin by how often games really land there, fitted from "
            f"{backtest_mod.FIRST_WEIGHT_SEASON} -- the season the extra point moved back and changed "
            f"how often six- and eight-point games happen. Totals cluster far less and use a plain "
            f"curve. The betting page's chances of covering and of the over come from a different "
            f"method: each game is played out {sim_mod.SIMULATIONS:,} times, drive by drive, with "
            f"each drive drawn from what drives in the same quarter and score situation did over "
            f"the {sim_mod.TABLE_SEASONS} seasons before, tuned to this projection. Tested on "
            f"seasons it never saw (2016-2025), it priced covers and overs better than these "
            f"curves, but both still score worse than a coin flip against the closing line: it is "
            f"less overconfident, not sharper."),
        "backtest": (
            f"Every season from {backtest_mod.FIRST_TEST_SEASON} is projected by a model fitted only on "
            f"the seasons before it, and its probabilities are scored with settings fitted only on "
            f"those seasons' held-out errors, never on in-sample ones, which are narrower than the "
            f"truth. Log-loss scores a probability: lower is better, and a coin flip scores "
            f"{__import__('math').log(2):.3f}. The closing line is the comparison throughout and is "
            f"never an input."),
        "disagreement": (
            f"How projections that differed from the closing line by about this much have resolved "
            f"held out: how often the result landed on the model's side of the line, and each "
            f"side's error in those games. Across every size of gap the model's side has come in "
            f"about half the time, and its error is worst exactly where the gap is largest. "
            f"Winning at standard betting prices needs "
            f"{projection_contract.Disagreement.BREAK_EVEN:.1%} of results, so a gap is not an edge. "
            f"The record is measured against closing lines; this game's gap is against the line "
            f"as it stood at the build, which can still move before kickoff."),
        "player_projection": (
            "A player's median and the range that held 80% of games like it, from a quantile "
            "regression on his recent games (weighted toward the latest), his snap share, his share "
            "of team targets or carries times team volume and his yards per opportunity, this game's "
            "implied team points and projected margin from the game model, and what the opponent "
            "has allowed to his position. A player with little history is pulled toward what his "
            "position produces at his snap share. Receptions are a count, so they are fitted on "
            "the count plus a random fraction, which keeps whole-number ranges honest; a range of "
            "whole catches includes both ends, so it holds about 90% of games rather than 80%. "
            "Held out, "
            "the medians beat a player's own recent average by only 3-4%: a single game is mostly "
            "noise, which is why every range is wide. A questionable player is projected as if "
            "active."),
        "anytime_td": (
            "The chance a running back, receiver or tight end scores a rushing or receiving "
            "touchdown, from a logistic fit on his recent scoring rate, red-zone opportunities "
            "(targets and carries inside the 10), touches, snap share and implied team points. "
            "The calibration table shows every held-out game sorted into tenths by projected "
            "chance, beside how often those players scored."),
        "break_even": (
            "The win rate a price demands before a bet stops losing money, margin included: 1 "
            "divided by the decimal odds. At -110 it is 52.4%. A side is refused outright when "
            "the model's own number is below it."),
        "book_belief": (
            "What a two-sided price says the book actually believes, with its margin removed "
            "by scaling both sides to sum to 100%. Our numbers are compared against this; the "
            "break-even is what a bet would have to clear. An anytime touchdown is usually "
            "priced on one side only and has no book's belief."),
        "closing_line_value": (
            "After the model disagreed with a line, did the line move toward the model by "
            "kickoff? It needs no bet and no outcome, and it separates from noise in a few "
            "hundred games, where profit takes many seasons. Each live build logs the model and "
            "the line for every game in the week, from the free schedule file, and each game "
            "is scored once, from its earliest logged row."),
        "graded_lines": (
            "No free source keeps prop-line history, so props are measured from lines this "
            "report logs itself. After the game each line from the last snapshot before "
            "kickoff is graded against the box score; a player who did not play is void, and "
            "a line landed on exactly is a push. A market's record is read once 300 lines are "
            "graded; until then every prop is not measured, whatever the gap."),
        "odds_credits": (
            "Prop prices come from The Odds API on a key shared with the Guardians report and a "
            "500-credit month. A snapshot costs one credit per market (five) and is taken at "
            "most once per window (midweek, late week, game day and close) per game, never "
            "after kickoff, never past this report's monthly cap, and never if it would leave "
            "fewer than the reserve on the key. A rebuild of an old report spends nothing."),
        "projection": "A projection states the home team's margin, the market's line at the build, what "
                      "drives the gap, and how the model has done on games held out of its own "
                      "fitting. The last of those is not optional: a margin with no record behind "
                      "it is described as a read on the two teams, never as a forecast, and a model "
                      "that does not beat the closing line says so in the same sentence.",
        "rank": "The small grey number beside a figure is its rank, 1 best: among all 32 teams, or "
                "among the players at that position who cleared the workload minimum. Cells are "
                "tinted by where that rank falls in its own field -- strongest for the top and bottom "
                "tenth, lighter for the rest of the top and bottom third, and left plain through the "
                f"middle. A counting total shows its rank only when that rank is {NOTABLE_COUNT_RANK}th "
                f"or better among players at the position -- otherwise the total stands on its own. "
                "Red is good and blue is bad, hot to cold, the same scale the Guardians "
                "report uses -- red against blue rather than green against red, so the two ends "
                "stay apart for a red-green colorblind reader.",
        "matchup": "Offense rate plus the rate the opposing defense allows, minus league average, all "
                   "from the weighted figures. Expected rates are held between 0% and 100%. An edge is "
                   "called only when the gap meets the metric's threshold.",
        "pass_grid": f"Pass attempts by air-yard depth (short under {plays.AIR_BUCKET_EDGES[0]}, "
                     f"intermediate under {plays.AIR_BUCKET_EDGES[1]}, deep beyond) and direction. Cells "
                     f"with fewer than 5 attempts are not shaded.",
        "run_lanes": "Designed runs by the lane nflfastR records: end, tackle or guard on either side, "
                     "or up the middle.",
    }
