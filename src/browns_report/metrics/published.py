"""nflverse's published team totals, recomputed from play-by-play.

This module exists to prove we read play-by-play the way nflverse does. The
report's own metrics use the definitions in `metrics.plays`; these functions
use nflverse's, and a network test compares them to the published
`stats_team_week` file for every team-game of a season.

Filters, each measured against all 570 team-games of 2025:

* `passing_epa` -- sum of `qb_epa` where `pass_attempt` or `sack`, two-point
  tries **included**. Matches 568 of 570; the two exceptions are a reversed
  sack recorded as `no_play` and an incomplete pass after a blocked field
  goal, which nflverse leaves out.
* `rushing_epa` -- sum of `epa` where `rush_attempt`, two-point tries and
  kneels included. Exact.
* `attempts`, `completions`, `carries`, `rushing_yards` -- two-point tries
  excluded; attempts exclude sacks. Exact.
* `passing_cpoe` -- mean `cpoe` over attempts. Exact.
* first downs -- nflfastR's `first_down_pass` / `first_down_rush`. Passing
  exact; rushing 569 of 570.
* `pt_att` -- punts not blocked. Exact.
"""

from __future__ import annotations

import pandas as pd

from browns_report.config import COMPETITIVE_SEASON_TYPES

COLUMNS = (
    "qb_epa", "epa", "pass_attempt", "sack", "rush_attempt", "two_point_attempt",
    "complete_pass", "yards_gained", "cpoe", "first_down_pass", "first_down_rush",
    "interception", "field_goal_attempt", "field_goal_result", "punt_attempt",
    "punt_blocked", "punt_inside_twenty", "timeout", "timeout_team",
    "game_id", "posteam", "defteam", "season_type",
)

# Team-games allowed to differ, with the reason documented above.
KNOWN_EXCEPTIONS = {"passing_epa": 2, "rushing_first_downs": 1}


def _flag(frame: pd.DataFrame, column: str) -> pd.Series:
    return frame[column].fillna(0).eq(1)


def team_totals(pbp: pd.DataFrame) -> pd.DataFrame:
    """One row per (game_id, team) with nflverse-named columns."""
    p = pbp[pbp["season_type"].isin(COMPETITIVE_SEASON_TYPES)]
    two = _flag(p, "two_point_attempt")
    attempt = _flag(p, "pass_attempt") & ~_flag(p, "sack") & ~two
    carry = _flag(p, "rush_attempt") & ~two

    offense = pd.DataFrame({
        "game_id": p["game_id"], "team": p["posteam"],
        "passing_epa": p["qb_epa"].where(_flag(p, "pass_attempt") | _flag(p, "sack"), 0).fillna(0),
        "rushing_epa": p["epa"].where(_flag(p, "rush_attempt"), 0).fillna(0),
        "attempts": attempt.astype(float),
        "completions": (_flag(p, "complete_pass") & ~two).astype(float),
        "carries": carry.astype(float),
        "rushing_yards": p["yards_gained"].where(carry, 0).fillna(0),
        "sacks_suffered": _flag(p, "sack").astype(float),
        "_cpoe_sum": p["cpoe"].where(attempt, 0).fillna(0),
        "_cpoe_n": (attempt & p["cpoe"].notna()).astype(float),
        "passing_first_downs": _flag(p, "first_down_pass").astype(float),
        "rushing_first_downs": _flag(p, "first_down_rush").astype(float),
        "fg_att": _flag(p, "field_goal_attempt").astype(float),
        "fg_made": p["field_goal_result"].eq("made").astype(float),
        "pt_att": (_flag(p, "punt_attempt") & ~_flag(p, "punt_blocked")).astype(float),
        "pt_inside_20": _flag(p, "punt_inside_twenty").astype(float),
    })
    offense = offense[offense["team"].notna()].groupby(["game_id", "team"]).sum()
    offense["passing_cpoe"] = offense["_cpoe_sum"] / offense["_cpoe_n"].where(offense["_cpoe_n"] > 0)
    offense = offense.drop(columns=["_cpoe_sum", "_cpoe_n"])

    defense = pd.DataFrame({"game_id": p["game_id"], "team": p["defteam"],
                            "def_interceptions": _flag(p, "interception").astype(float)})
    defense = defense[defense["team"].notna()].groupby(["game_id", "team"]).sum()

    timeouts = p[_flag(p, "timeout") & p["timeout_team"].notna()]
    timeouts = timeouts.groupby(["game_id", "timeout_team"]).size().rename("timeouts")
    timeouts.index.names = ["game_id", "team"]

    return offense.join(defense, how="outer").join(timeouts, how="left").fillna(
        {"def_interceptions": 0, "timeouts": 0}).reset_index()
