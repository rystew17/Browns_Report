"""Unit views: the detail inside a unit matchup.

* **Pass grid** -- pass attempts split by air-yard depth (short, intermediate,
  deep) and direction (left, middle, right): nine cells, each with attempts,
  completion rate and EPA per attempt. For an offense, where it throws and how
  well; for a defense, where it is thrown on and what it allows.
* **Run lanes** -- designed runs split into seven lanes (left end, left
  tackle, left guard, middle, right guard, right tackle, right end), each with
  carries, yards per carry, EPA per carry and success rate.
* **Matchup expectation** -- offense rate plus defense rate allowed minus the
  league rate: the simplest additive estimate of what a unit matchup should
  produce, used to rank which matchups are most lopsided.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from browns_report.metrics.plays import AIR_BUCKETS, PASS_LOCATIONS, RUN_LANES

_TEAM_COLUMN = {"offense": "posteam", "defense": "defteam"}


def _selection(plays: pd.DataFrame, team: str, side: str, game_ids) -> pd.DataFrame:
    column = _TEAM_COLUMN[side]
    return plays[(plays[column] == team) & plays["game_id"].isin(set(game_ids))]


def _ratio(num, den) -> float:
    return float(num) / float(den) if den else math.nan


def pass_grid(plays: pd.DataFrame, *, team: str, side: str, game_ids) -> pd.DataFrame:
    p = _selection(plays, team, side, game_ids)
    p = p[p["has_air_yards"] & p["pass_location"].isin(PASS_LOCATIONS)]
    rows = []
    for bucket in AIR_BUCKETS:
        for location in PASS_LOCATIONS:
            cell = p[(p["air_bucket"] == bucket) & (p["pass_location"] == location)]
            attempts = len(cell)
            completions = int(cell["is_completion"].sum())
            epa = float(cell["epa"].fillna(0).sum())
            rows.append({
                "depth": bucket, "direction": location, "attempts": attempts,
                "completions": completions, "epa": epa,
                "completion_rate": _ratio(completions, attempts),
                "epa_per_attempt": _ratio(epa, attempts),
            })
    return pd.DataFrame(rows)


def run_lanes(plays: pd.DataFrame, *, team: str, side: str, game_ids) -> pd.DataFrame:
    p = _selection(plays, team, side, game_ids)
    p = p[p["run_lane"].isin(RUN_LANES)]
    rows = []
    for lane in RUN_LANES:
        cell = p[p["run_lane"] == lane]
        carries = len(cell)
        yards = float(cell["yards_gained"].fillna(0).sum())
        epa = float(cell["epa"].fillna(0).sum())
        successes = float(cell["success"].fillna(0).sum())
        rows.append({
            "lane": lane, "carries": carries, "yards": yards, "epa": epa,
            "yards_per_carry": _ratio(yards, carries),
            "epa_per_carry": _ratio(epa, carries),
            "success_rate": _ratio(successes, carries),
        })
    return pd.DataFrame(rows)


def matchup_expectation(offense: float, defense_allowed: float, league: float) -> float:
    """offense + defense allowed - league; NaN if any input is missing."""
    values = np.array([offense, defense_allowed, league], dtype=float)
    if np.isnan(values).any():
        return math.nan
    return float(offense + defense_allowed - league)
