"""Drives: what a team did with each possession.

Built on nflfastR's `fixed_drive`, which numbers possessions consistently
within a game, and `fixed_drive_result` (Touchdown, Field goal, Punt,
Turnover, Turnover on downs, Missed field goal, End of half, Opp touchdown,
Safety).

**Points on a drive** are the change in the possessing team's score from the
drive's first play to its last: a touchdown plus the extra point counts 7, a
field goal 3, and a drive that ends in a pick-six counts 0 for the offense.
Defensive and return touchdowns therefore never inflate an offense's points
per drive.

**Starting field position** is the yard line of the drive's first down-and-
distance play, expressed as the offense's own yard line (own 25 = 25).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from browns_report.metrics.team import SIDES

_RESULTS = {
    "touchdowns": "Touchdown",
    "field_goals": "Field goal",
    "punts": "Punt",
    "turnovers": "Turnover",
    "turnovers_on_downs": "Turnover on downs",
}

DRIVE_RATES: dict[str, tuple[str, str]] = {
    "points_per_drive": ("points", "drives"),
    "yards_per_drive": ("yards", "drives"),
    "plays_per_drive": ("scrimmage_plays", "drives"),
    "touchdown_rate": ("touchdowns", "drives"),
    "field_goal_rate": ("field_goals", "drives"),
    "punt_rate": ("punts", "drives"),
    "three_and_out_rate": ("three_and_outs", "drives"),
    "turnover_rate": ("turnovers", "drives"),
    "start_own_yardline": ("start_own_yardline", "drives"),
    "red_zone_td_rate": ("red_zone_touchdowns", "red_zone_trips"),
    "red_zone_trips_per_game": ("red_zone_trips", "games"),
    "time_of_possession_per_game": ("possession_seconds", "games"),
}


def clock_seconds(text) -> float:
    """nflfastR's "M:SS" drive clock as seconds; NaN when absent or malformed."""
    if not isinstance(text, str) or ":" not in text:
        return float("nan")
    minutes, _, seconds = text.partition(":")
    try:
        return int(minutes) * 60 + int(seconds)
    except ValueError:
        return float("nan")


def drive_table(plays: pd.DataFrame) -> pd.DataFrame:
    """One row per drive. `plays` must be prepared.

    A drive must contain at least one down-and-distance play. nflfastR gives
    the extra point after a defensive or return touchdown its own drive
    number under the scoring team, which would otherwise count as a one-play
    "possession" worth one point -- measured on 2025, it was the reason final
    scores exceeded drive points by 6 rather than 7.
    """
    p = plays[plays["fixed_drive"].notna() & plays["posteam"].notna()]
    p = p.sort_values(["game_id", "play_id"])
    keys = ["game_id", "posteam", "fixed_drive"]
    real = p[p["down"].notna()][keys].drop_duplicates()
    p = p.merge(real, on=keys, how="inner")
    grouped = p.groupby(keys, sort=True)

    drives = grouped.agg(
        defteam=("defteam", "first"),
        result=("fixed_drive_result", "first"),
        first_downs=("drive_first_downs", "max"),
        inside20=("drive_inside20", "max"),
        start_score=("posteam_score", "min"),
        end_score=("posteam_score_post", "max"),
        clock=("drive_time_of_possession", "first"),
    )
    drives["possession_seconds"] = drives["clock"].map(clock_seconds)
    scrimmage = p[p["is_scrimmage"]].groupby(keys)
    drives["scrimmage_plays"] = scrimmage.size()
    drives["yards"] = scrimmage["yards_gained"].sum()
    drives["start_yardline_100"] = p[p["down"].notna()].groupby(keys)["yardline_100"].first()

    drives = drives.reset_index().rename(columns={"posteam": "team"})
    drives["scrimmage_plays"] = drives["scrimmage_plays"].fillna(0)
    drives["yards"] = drives["yards"].fillna(0)
    drives["points"] = (drives["end_score"] - drives["start_score"]).clip(lower=0).fillna(0)
    drives["three_and_out"] = (drives["result"] == "Punt") & (drives["first_downs"].fillna(0) == 0)
    drives["red_zone_trip"] = drives["inside20"].fillna(0) == 1
    return drives


def game_totals(drives: pd.DataFrame, side: str) -> pd.DataFrame:
    """Drive atoms per (game_id, team). Defense rows are drives faced."""
    team_column = "team" if side == "offense" else "defteam"
    d = drives
    data = pd.DataFrame({
        "game_id": d["game_id"], "team": d[team_column],
        "drives": 1.0,
        "points": d["points"],
        "yards": d["yards"],
        "scrimmage_plays": d["scrimmage_plays"],
        "three_and_outs": d["three_and_out"].astype(float),
        "red_zone_trips": d["red_zone_trip"].astype(float),
        "red_zone_touchdowns": (d["red_zone_trip"] & (d["result"] == "Touchdown")).astype(float),
        "possession_seconds": d["possession_seconds"].fillna(0.0),
    })
    for name, result in _RESULTS.items():
        data[name] = (d["result"] == result).astype(float)
    # A drive with no down-and-distance play (a kneel-down, a turnover on a
    # kickoff) has no starting yard line; it still counts as a drive, so the
    # average uses only drives that have one.
    has_start = d["start_yardline_100"].notna()
    data["start_own_yardline"] = np.where(has_start, 100 - d["start_yardline_100"].fillna(0), 0.0)
    data["drives_with_start"] = has_start.astype(float)
    data = data[data["team"].notna()]
    totals = data.groupby(["game_id", "team"], sort=True).sum().reset_index()
    totals.insert(2, "side", side)
    return totals


def rates(summed: pd.DataFrame) -> pd.DataFrame:
    keep = [c for c in ("team", "side", "games") if c in summed.columns]
    out = summed[keep].copy()
    for rate, (numerator, denominator) in DRIVE_RATES.items():
        if rate == "start_own_yardline":
            denominator = "drives_with_start"
        if denominator not in summed.columns:
            out[rate] = np.nan
            continue
        den = summed[denominator].to_numpy(dtype=float)
        num = summed[numerator].to_numpy(dtype=float)
        out[rate] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    for sample in ("drives", "drives_with_start", "red_zone_trips", "games"):
        if sample in summed.columns:
            out[sample] = summed[sample].to_numpy()
    return out


__all__ = ["SIDES", "drive_table", "game_totals", "rates", "DRIVE_RATES"]
