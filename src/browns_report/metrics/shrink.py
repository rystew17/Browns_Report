"""Shrinking rates toward league average by how much evidence supports them.

A rate from two red-zone trips is not a fact about a team. Left alone it
ranks CLE 32nd on an 0-for-2 and drags every figure built on it; the report
would be manufacturing conclusions out of noise.

So each rate is pulled toward the league's rate in proportion to its own
sample:

    shrunk = w * observed + (1 - w) * league,    w = n / (n + k)

`n` is the metric's own denominator -- red-zone trips for red-zone rate,
dropbacks for EPA per dropback, games for per-game figures -- and `k` is the
stabilization constant for that metric: the sample at which the observed rate
and the league rate carry equal weight.

**The constants are deliberately light.** Their job is to stop a single
absurd tail -- 0 for 2 in the red zone ranking a team last and projecting an
expected red-zone rate near zero -- not to wash out a real weakness. A team
that was bad last season and bad again in week 1 must still read as bad. At
k = 5 trips, two trips keep nearly a third of their own weight, and a team
whose two seasons agree stays well clear of league average.

This runs on each season separately, before the seasons are weighted together
(`metrics.blend`), so the raw per-season columns the report also shows stay
raw.

**The constants are judgment, not measurement.** They are set to roughly where
each metric is half-stable in public work, and they are the kind of thing the
projection backtests (Stage 7) can fit properly. Changing one changes only how
fast a young sample earns its place.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Stabilizer:
    denominator: str   # the column holding this metric's sample size
    k: float           # sample at which team and league weigh equally


# Per-play and per-attempt rates take their own denominators; per-game figures
# take games, so k is in games.
STABILIZERS: dict[str, Stabilizer] = {
    # Efficiency, per play
    "epa_per_play": Stabilizer("plays", 60),
    "success_rate": Stabilizer("plays", 60),
    "yards_per_play": Stabilizer("offensive_plays", 60),
    "epa_per_dropback": Stabilizer("dropbacks", 40),
    "dropback_success_rate": Stabilizer("dropbacks", 40),
    "explosive_pass_rate": Stabilizer("dropbacks", 40),
    "sack_rate": Stabilizer("dropbacks", 30),
    "hit_or_sack_rate": Stabilizer("dropbacks", 30),
    "epa_per_designed_run": Stabilizer("designed_runs", 35),
    "run_success_rate": Stabilizer("designed_runs", 35),
    "yards_per_designed_run": Stabilizer("designed_runs", 35),
    "stuff_rate": Stabilizer("designed_runs", 35),
    "explosive_run_rate": Stabilizer("designed_runs", 35),
    "completion_rate": Stabilizer("pass_attempts", 30),
    "yards_per_attempt": Stabilizer("pass_attempts", 30),
    "interception_rate": Stabilizer("pass_attempts", 50),
    "yards_per_carry": Stabilizer("carries", 35),
    "cpoe": Stabilizer("cpoe_n", 40),
    "adot": Stabilizer("air_yards_n", 25),
    "havoc_rate": Stabilizer("plays", 60),
    "dropback_rate": Stabilizer("plays", 40),
    "early_neutral_proe": Stabilizer("early_neutral_pass_oe_n", 30),
    "neutral_seconds_per_play": Stabilizer("pace_snaps", 30),
    "fumble_recovery_rate": Stabilizer("fumbles", 6),
    # Situational
    "third_down_rate": Stabilizer("third_down_attempts", 12),
    "fourth_down_rate": Stabilizer("fourth_down_attempts", 4),
    "two_minute_epa_per_play": Stabilizer("two_minute_plays", 20),
    "leading_epa_per_play": Stabilizer("leading_plays", 40),
    "trailing_epa_per_play": Stabilizer("trailing_plays", 40),
    "one_score_epa_per_play": Stabilizer("one_score_plays", 50),
    # Drives
    "points_per_drive": Stabilizer("drives", 12),
    "yards_per_drive": Stabilizer("drives", 12),
    "plays_per_drive": Stabilizer("drives", 12),
    "touchdown_rate": Stabilizer("drives", 12),
    "field_goal_rate": Stabilizer("drives", 12),
    "punt_rate": Stabilizer("drives", 12),
    "three_and_out_rate": Stabilizer("drives", 12),
    "turnover_rate": Stabilizer("drives", 15),
    "start_own_yardline": Stabilizer("drives_with_start", 10),
    "red_zone_td_rate": Stabilizer("red_zone_trips", 5),
    # Per game
    "points_per_game": Stabilizer("games", 1.5),
    "points_allowed_per_game": Stabilizer("games", 1.5),
    "point_differential_per_game": Stabilizer("games", 1.5),
    "epa_per_game": Stabilizer("games", 1.5),
    "total_yards_per_game": Stabilizer("games", 1.5),
    "pass_yards_per_game": Stabilizer("games", 1.5),
    "rush_yards_per_game": Stabilizer("games", 1.5),
    "first_downs_per_game": Stabilizer("games", 1.5),
    "offensive_plays_per_game": Stabilizer("games", 1.0),
    "dropbacks_per_game": Stabilizer("games", 1.0),
    "designed_runs_per_game": Stabilizer("games", 1.0),
    "sacks_per_game": Stabilizer("games", 1.5),
    "giveaways_per_game": Stabilizer("games", 2),
    "turnover_margin_per_game": Stabilizer("games", 2),
    "red_zone_trips_per_game": Stabilizer("games", 1.5),
    "time_of_possession_per_game": Stabilizer("games", 1.0),
    "penalties_per_game": Stabilizer("games", 1.5),
    "penalty_yards_per_game": Stabilizer("games", 1.5),
    "fourth_down_go_rate": Stabilizer("fourth_decisions", 6),
    "short_fourth_down_go_rate": Stabilizer("short_fourth_decisions", 3),
    "st_oa_per_game": Stabilizer("games", 2),
    # Kicking
    "fg_rate": Stabilizer("fg_attempts", 5),
    "xp_rate": Stabilizer("xp_attempts", 6),
    "punt_inside20_rate": Stabilizer("punts", 6),
}


def weight(sample: float, k: float) -> float:
    """n / (n + k); zero evidence gives zero weight to the observation."""
    if sample is None or not np.isfinite(sample) or sample <= 0:
        return 0.0
    return float(sample) / (float(sample) + k)


def shrink_frame(frame: pd.DataFrame | None, league: pd.Series | None,
                 stabilizers: dict[str, Stabilizer] = STABILIZERS) -> pd.DataFrame | None:
    """Shrink every stabilizable rate in `frame` toward the `league` row.

    A metric is left untouched when it has no stabilizer, no league value, or
    its denominator is not carried on the frame -- shrinking toward nothing is
    worse than not shrinking.
    """
    if frame is None or frame.empty or league is None:
        return frame
    out = frame.copy()
    for metric, stabilizer in stabilizers.items():
        if metric not in out.columns or stabilizer.denominator not in out.columns:
            continue
        if metric not in league or pd.isna(league[metric]):
            continue
        league_value = float(league[metric])
        samples = out[stabilizer.denominator].to_numpy(dtype=float)
        weights = np.array([weight(n, stabilizer.k) for n in samples])
        observed = out[metric].to_numpy(dtype=float)
        shrunk = weights * np.nan_to_num(observed, nan=league_value) + (1 - weights) * league_value
        # A metric with no observation at all is the league value, not NaN:
        # that is what "no evidence" means once everything is shrunk.
        out[metric] = shrunk
    return out
