"""Unit matchups: where one team's unit meets the other's, and who has the edge.

Each matchup sets an offense's rate against the rate the opposing defense
allows, on the same metric, and asks what the meeting should produce:

    expectation = offense + defense allowed - league

`delta` is that expectation's distance from league average, signed so that
positive always favors the offense (for metrics where lower is better, such
as hit-or-sack rate, the sign is flipped). An **edge** is called only when
`delta` clears the metric's threshold; inside it the matchup is **even**.

**Which season.** Matchups read the weighted window (`metrics.blend`): mainly
the season in progress, with the previous season filling in while it is
young. Without a weighted window they fall back to the season in progress if
both teams have played, and the previous season if not. The window used is
carried on every matchup so the page can say which it was.

**What to watch** ranks matchups by `|delta| / threshold`, so a gap in EPA
per dropback and a gap in red-zone rate are compared in units of their own
threshold rather than their raw size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping

import pandas as pd

from browns_report.metrics.profile import DIRECTIONS, WindowProfile
from browns_report.metrics.units import matchup_expectation

# Float slack when comparing a gap to its threshold.
THRESHOLD_TOLERANCE = 1e-9

# Special teams over league average, EPA per game, needed to call an edge.
ST_EDGE_THRESHOLD = 1.0


@dataclass(frozen=True)
class MatchupSpec:
    key: str
    title: str
    unit: str        # "team" reads offense/defense frames; "drives" the drive frames
    metric: str
    label: str
    kind: str        # formatting kind for the renderer
    threshold: float
    # For EPA matchups, the offense's per-game volume of the plays the metric
    # is measured over. The gap times that volume is what the matchup is worth
    # in points per game -- which is the part a reader can actually use.
    volume: str | None = None


UNIT_MATCHUPS: tuple[MatchupSpec, ...] = (
    MatchupSpec("pass", "Passing game", "team", "epa_per_dropback",
                "EPA per dropback", "epa", 0.05, volume="dropbacks_per_game"),
    MatchupSpec("run", "Running game", "team", "epa_per_designed_run",
                "EPA per designed run", "epa", 0.05, volume="designed_runs_per_game"),
    MatchupSpec("protection", "Protection vs. pass rush", "team", "hit_or_sack_rate",
                "Hit-or-sack rate", "pct", 0.02),
    MatchupSpec("explosive", "Explosive passing", "team", "explosive_pass_rate",
                "Explosive pass rate", "pct", 0.02),
    MatchupSpec("third_down", "Third down", "team", "third_down_rate",
                "Third-down conversion rate", "pct", 0.05),
    MatchupSpec("red_zone", "Red zone", "drives", "red_zone_td_rate",
                "Red-zone touchdown rate", "pct", 0.08),
)


@dataclass(frozen=True)
class Side:
    team: str
    value: float | None
    rank: int | None
    games: int
    prior_share: float | None = None  # weighted window only


@dataclass(frozen=True)
class Matchup:
    spec: MatchupSpec
    window: str
    offense: Side
    defense: Side
    league: float | None
    teams: int
    expectation: float | None
    delta: float | None   # positive favors the offense
    edge: str             # "offense", "defense", "even" or "unknown"
    volume_per_game: float | None = None
    # Points per game the gap is worth, for EPA matchups.
    worth: float | None = None

    @property
    def score(self) -> float:
        return 0.0 if self.delta is None else abs(self.delta) / self.spec.threshold

    @property
    def edge_team(self) -> str | None:
        return {"offense": self.offense.team, "defense": self.defense.team}.get(self.edge)


def _number(value) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def _lookup(frame: pd.DataFrame | None, team: str, metric: str) -> float | None:
    if frame is None or frame.empty or team not in frame.index or metric not in frame.columns:
        return None
    return _number(frame.loc[team, metric])


def choose_window(windows: Mapping[str, WindowProfile], teams: Iterable[str]) -> str:
    if "blend" in windows:
        return "blend"
    season = windows.get("season")
    if season is not None and all(season.games.get(team) for team in teams):
        return "season"
    return "prior"


def _frames(window: WindowProfile, unit: str):
    if unit == "drives":
        return (window.drives_offense, window.drives_defense,
                window.league.get("drives_offense"),
                window.ranks.get("drives_offense"), window.ranks.get("drives_defense"))
    return (window.offense, window.defense, window.league.get("offense"),
            window.ranks.get("offense"), window.ranks.get("defense"))


def unit_matchup(windows: Mapping[str, WindowProfile], spec: MatchupSpec,
                 offense_team: str, defense_team: str,
                 window_label: str | None = None) -> Matchup:
    label = window_label or choose_window(windows, (offense_team, defense_team))
    window = windows[label]
    offense, defense, league_row, offense_ranks, defense_ranks = _frames(window, spec.unit)

    offense_value = _lookup(offense, offense_team, spec.metric)
    defense_value = _lookup(defense, defense_team, spec.metric)
    league = None if league_row is None or spec.metric not in league_row else _number(
        league_row[spec.metric])
    offense_rank = _lookup(offense_ranks, offense_team, spec.metric)
    defense_rank = _lookup(defense_ranks, defense_team, spec.metric)

    expectation = matchup_expectation(
        math.nan if offense_value is None else offense_value,
        math.nan if defense_value is None else defense_value,
        math.nan if league is None else league)
    if not math.isnan(expectation) and spec.kind == "pct":
        # A rate cannot leave 0-100%. The additive form can push past either
        # end when a small-sample rate is extreme (a team 0-for-2 in the red
        # zone after one game), so the expectation is held inside the range.
        expectation = min(max(expectation, 0.0), 1.0)
    if math.isnan(expectation) or league is None:
        expectation, delta, edge = None, None, "unknown"
    else:
        raw = expectation - league
        delta = raw if DIRECTIONS[spec.metric] else -raw
        # Meeting the threshold counts. Without the tolerance, 0.07 + 0.09 -
        # 0.09 - 0.09 lands a hair under -0.02 and a gap exactly at the
        # threshold is called even.
        if delta >= spec.threshold - THRESHOLD_TOLERANCE:
            edge = "offense"
        elif delta <= -spec.threshold + THRESHOLD_TOLERANCE:
            edge = "defense"
        else:
            edge = "even"

    volume = _lookup(offense, offense_team, spec.volume) if spec.volume else None
    worth = None if (delta is None or volume is None) else delta * volume

    teams = 0 if offense is None else len(offense)
    return Matchup(
        spec=spec, window=label,
        offense=Side(offense_team, offense_value,
                     None if offense_rank is None else int(offense_rank),
                     len(window.games.get(offense_team, [])),
                     window.prior_share.get(offense_team)),
        defense=Side(defense_team, defense_value,
                     None if defense_rank is None else int(defense_rank),
                     len(window.games.get(defense_team, [])),
                     window.prior_share.get(defense_team)),
        league=league, teams=teams, expectation=expectation, delta=delta, edge=edge,
        volume_per_game=volume, worth=worth,
    )


def matchups_for(windows: Mapping[str, WindowProfile], offense_team: str,
                 defense_team: str) -> list[Matchup]:
    return [unit_matchup(windows, spec, offense_team, defense_team) for spec in UNIT_MATCHUPS]


def what_to_watch(matchups: Iterable[Matchup], limit: int = 3) -> list[Matchup]:
    """The most lopsided matchups with a called edge, most lopsided first.

    Ties break on matchup key and offense team, so the order never depends on
    input order.
    """
    called = [m for m in matchups if m.edge in ("offense", "defense")]
    return sorted(called, key=lambda m: (-m.score, m.spec.key, m.offense.team))[:limit]


@dataclass(frozen=True)
class SpecialTeamsEdge:
    window: str
    values: dict[str, float | None]
    ranks: dict[str, int | None]
    difference: float | None
    edge_team: str | None


def special_teams_edge(windows: Mapping[str, WindowProfile],
                       teams: tuple[str, str]) -> SpecialTeamsEdge:
    label = choose_window(windows, teams)
    window = windows[label]
    values = {t: _lookup(window.special_teams, t, "st_oa_per_game") for t in teams}
    ranks_frame = window.ranks.get("special_teams")
    ranks = {t: (None if (r := _lookup(ranks_frame, t, "st_oa_per_game")) is None else int(r))
             for t in teams}
    first, second = teams
    if values[first] is None or values[second] is None:
        return SpecialTeamsEdge(label, values, ranks, None, None)
    difference = values[first] - values[second]
    edge = None
    if difference >= ST_EDGE_THRESHOLD:
        edge = first
    elif difference <= -ST_EDGE_THRESHOLD:
        edge = second
    return SpecialTeamsEdge(label, values, ranks, difference, edge)
