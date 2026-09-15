"""What a play is, decided once.

Every metric in the report agrees on which rows count, because every metric
reads the flags added here rather than filtering play-by-play itself. The
definitions follow nflfastR's own columns:

* **Scrimmage play** -- `pass == 1` or `rush == 1`, with an EPA value, not a
  two-point try, not a kneel or spike. Includes plays wiped out by penalty
  (`no_play`), whose EPA carries the penalty's cost; that is the standard
  EPA/play definition.
* **Dropback** -- a scrimmage play with `pass == 1`: attempts, sacks and
  scrambles alike. A scramble is the quarterback's decision on a called pass.
* **Designed run** -- a scrimmage play with `rush == 1`, which excludes
  scrambles.
* **Pass attempt** -- `pass_attempt == 1`, not a sack, not a two-point try.
  This is the filter that reproduces nflverse's published attempts exactly.

Thresholds are named constants so the glossary can quote them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NEUTRAL_WP = (0.20, 0.80)
TWO_MINUTES = 120          # seconds left in the half
ONE_SCORE = 8              # points
EXPLOSIVE_PASS_YARDS = 20  # dropbacks gaining at least this many
EXPLOSIVE_RUN_YARDS = 10   # designed runs gaining at least this many
# Tempo counts game-clock seconds between consecutive snaps on a drive. Gaps
# longer than this include a stoppage (timeout, review, quarter break) and are
# not tempo. Clock stoppages after incompletions shorten gaps too, so compare
# teams on this figure rather than reading it as real seconds.
MAX_PACE_GAP_SECONDS = 60

# Air-yard depth of a pass attempt, by where it was caught or thrown to.
AIR_BUCKETS = ("short", "intermediate", "deep")
AIR_BUCKET_EDGES = (10, 20)  # short < 10 <= intermediate < 20 <= deep
PASS_LOCATIONS = ("left", "middle", "right")
RUN_LANES = ("left end", "left tackle", "left guard", "middle",
             "right guard", "right tackle", "right end")


def _flag(frame: pd.DataFrame, column: str) -> pd.Series:
    return frame[column].fillna(0).astype(float).eq(1)


def prepare(pbp: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of play-by-play with the report's classification flags."""
    p = pbp.copy()
    two_point = _flag(p, "two_point_attempt")
    sack = _flag(p, "sack")

    p["is_two_point"] = two_point
    p["is_scrimmage"] = ((_flag(p, "pass") | _flag(p, "rush")) & p["epa"].notna()
                         & ~two_point & ~_flag(p, "qb_kneel") & ~_flag(p, "qb_spike"))
    p["is_dropback"] = p["is_scrimmage"] & _flag(p, "pass")
    p["is_designed_run"] = p["is_scrimmage"] & _flag(p, "rush")
    p["is_pass_attempt"] = _flag(p, "pass_attempt") & ~sack & ~two_point
    p["is_completion"] = p["is_pass_attempt"] & _flag(p, "complete_pass")
    p["is_sack"] = p["is_dropback"] & sack
    p["is_hit_or_sack"] = p["is_dropback"] & (sack | _flag(p, "qb_hit"))
    p["is_interception"] = p["is_dropback"] & _flag(p, "interception")
    p["is_fumble"] = p["is_scrimmage"] & _flag(p, "fumble")
    p["is_fumble_lost"] = p["is_scrimmage"] & _flag(p, "fumble_lost")
    p["has_air_yards"] = p["is_pass_attempt"] & p["air_yards"].notna()
    p["has_cpoe"] = p["is_pass_attempt"] & p["cpoe"].notna()

    # Traditional box-score counting, matching how the league keeps team
    # totals: every pass attempt and sack is a passing play (sack yards count
    # against net passing), every rush attempt -- scrambles and kneels
    # included -- is a rushing play, and two-point tries count for neither.
    # Plays wiped out by penalty gain no yards. `pass_attempt` is 1 on sacks
    # in nflfastR, which is what makes these filters reproduce nflverse.
    p["is_pass_play"] = _flag(p, "pass_attempt") & ~two_point
    p["is_carry"] = _flag(p, "rush_attempt") & ~two_point
    p["is_offensive_play"] = p["is_pass_play"] | p["is_carry"]
    p["giveaway_count"] = np.where(
        p["is_offensive_play"],
        _flag(p, "interception").astype(float) + _flag(p, "fumble_lost").astype(float), 0.0)
    p["has_giveaway"] = p["giveaway_count"] > 0
    p["first_down_count"] = (_flag(p, "first_down_pass").astype(float)
                             + _flag(p, "first_down_rush").astype(float)
                             + _flag(p, "first_down_penalty").astype(float))
    p["has_first_down"] = p["first_down_count"] > 0

    yards = p["yards_gained"].fillna(0)
    p["is_explosive_pass"] = p["is_dropback"] & (yards >= EXPLOSIVE_PASS_YARDS)
    p["is_explosive_run"] = p["is_designed_run"] & (yards >= EXPLOSIVE_RUN_YARDS)
    p["is_stuff"] = p["is_designed_run"] & (yards <= 0)

    p["is_neutral"] = (p["wp"].between(*NEUTRAL_WP)
                       & (p["half_seconds_remaining"] > TWO_MINUTES))
    p["is_early_down"] = p["down"].isin([1, 2])
    p["is_early_neutral"] = p["is_scrimmage"] & p["is_early_down"] & p["is_neutral"]
    p["is_early_neutral_xpass"] = p["is_early_neutral"] & p["pass_oe"].notna()
    p["is_two_minute"] = p["is_scrimmage"] & (p["half_seconds_remaining"] <= TWO_MINUTES)

    scrimmage = p[p["is_scrimmage"]].sort_values(["game_id", "play_id"])
    previous = scrimmage.groupby(["game_id", "posteam", "fixed_drive"])[
        "game_seconds_remaining"].shift(1)
    p["seconds_since_prev_snap"] = (previous - scrimmage["game_seconds_remaining"]).reindex(p.index)
    p["has_pace"] = (p["is_scrimmage"] & p["is_neutral"]
                     & p["seconds_since_prev_snap"].between(0, MAX_PACE_GAP_SECONDS))

    diff = p["score_differential"]
    p["is_leading"] = p["is_scrimmage"] & (diff > 0)
    p["is_trailing"] = p["is_scrimmage"] & (diff < 0)
    p["is_one_score"] = p["is_scrimmage"] & (diff.abs() <= ONE_SCORE)

    p["is_third_converted"] = _flag(p, "third_down_converted") & ~two_point
    p["is_third_decided"] = (p["is_third_converted"]
                             | (_flag(p, "third_down_failed") & ~two_point))
    p["is_fourth_converted"] = _flag(p, "fourth_down_converted") & ~two_point
    p["is_fourth_decided"] = (p["is_fourth_converted"]
                              | (_flag(p, "fourth_down_failed") & ~two_point))

    # Havoc is credited to the defense: a tackle for loss, sack, interception,
    # pass defensed or forced fumble.
    p["is_havoc"] = p["is_scrimmage"] & (
        _flag(p, "tackled_for_loss") | sack | _flag(p, "interception")
        | p["pass_defense_1_player_id"].notna()
        | p["forced_fumble_player_1_player_id"].notna())

    air = p["air_yards"]
    p["air_bucket"] = np.select(
        [p["has_air_yards"] & (air < AIR_BUCKET_EDGES[0]),
         p["has_air_yards"] & (air >= AIR_BUCKET_EDGES[0]) & (air < AIR_BUCKET_EDGES[1]),
         p["has_air_yards"] & (air >= AIR_BUCKET_EDGES[1])],
        list(AIR_BUCKETS), default=None)

    location = p["run_location"].fillna("")
    gap = p["run_gap"].fillna("")
    lane = np.where(location == "middle", "middle",
                    np.where(location.isin(["left", "right"]) & gap.isin(["end", "tackle", "guard"]),
                             location + " " + gap, None))
    p["run_lane"] = np.where(p["is_designed_run"], lane, None)
    return p
