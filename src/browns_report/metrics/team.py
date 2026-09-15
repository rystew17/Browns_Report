"""Team totals per game, and the rates computed from them.

The rule carried over from guards-report: **sum counting stats over a window,
then compute rates. Never average rates.** A team's EPA/play over five games
is total EPA over total plays, not the mean of five per-game figures, and a
league average is the sum over every team, not the mean of 32 team rates.

So this module has two halves. `game_totals` produces one row of atoms --
counts and sums -- per game, team and side. `rates` turns any sum of those
rows (one game, five games, a season, the whole league) into rates.

*Offense* rows describe what a team's offense did; *defense* rows describe
what its defense allowed. Across the league the two are the same plays, so
league offense EPA/play equals league defense EPA/play by construction -- a
self-check the tests rely on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SIDES = ("offense", "defense")
_TEAM_COLUMN = {"offense": "posteam", "defense": "defteam"}

# name -> (flags that must all be true, value column or None to count)
TOTALS: dict[str, tuple[tuple[str, ...], str | None]] = {
    "plays": (("is_scrimmage",), None),
    "epa": (("is_scrimmage",), "epa"),
    "successes": (("is_scrimmage",), "success"),
    "dropbacks": (("is_dropback",), None),
    "dropback_epa": (("is_dropback",), "epa"),
    "dropback_successes": (("is_dropback",), "success"),
    "designed_runs": (("is_designed_run",), None),
    "run_epa": (("is_designed_run",), "epa"),
    "run_successes": (("is_designed_run",), "success"),
    "run_yards": (("is_designed_run",), "yards_gained"),
    "stuffs": (("is_stuff",), None),
    "explosive_runs": (("is_explosive_run",), None),
    "explosive_passes": (("is_explosive_pass",), None),
    "sacks": (("is_sack",), None),
    "hits_or_sacks": (("is_hit_or_sack",), None),
    "pass_attempts": (("is_pass_attempt",), None),
    "completions": (("is_completion",), None),
    "air_yards": (("has_air_yards",), "air_yards"),
    "air_yards_n": (("has_air_yards",), None),
    "cpoe": (("has_cpoe",), "cpoe"),
    "cpoe_n": (("has_cpoe",), None),
    "interceptions": (("is_interception",), None),
    "fumbles": (("is_fumble",), None),
    "fumbles_lost": (("is_fumble_lost",), None),
    "havoc_plays": (("is_havoc",), None),
    "early_neutral_plays": (("is_early_neutral",), None),
    "early_neutral_pass_oe": (("is_early_neutral_xpass",), "pass_oe"),
    "early_neutral_pass_oe_n": (("is_early_neutral_xpass",), None),
    "third_down_conversions": (("is_third_converted",), None),
    "third_down_attempts": (("is_third_decided",), None),
    "fourth_down_conversions": (("is_fourth_converted",), None),
    "fourth_down_attempts": (("is_fourth_decided",), None),
    "leading_plays": (("is_leading",), None),
    "leading_epa": (("is_leading",), "epa"),
    "trailing_plays": (("is_trailing",), None),
    "trailing_epa": (("is_trailing",), "epa"),
    "one_score_plays": (("is_one_score",), None),
    "one_score_epa": (("is_one_score",), "epa"),
    "two_minute_plays": (("is_two_minute",), None),
    "two_minute_epa": (("is_two_minute",), "epa"),
    "pace_seconds": (("has_pace",), "seconds_since_prev_snap"),
    "pace_snaps": (("has_pace",), None),
    # Traditional team stats.
    "offensive_plays": (("is_offensive_play",), None),
    "total_yards": (("is_offensive_play",), "yards_gained"),
    "net_pass_yards": (("is_pass_play",), "yards_gained"),
    "gross_pass_yards": (("is_completion",), "yards_gained"),
    "carries": (("is_carry",), None),
    "rush_yards": (("is_carry",), "yards_gained"),
    "first_downs": (("has_first_down",), "first_down_count"),
    "giveaways": (("has_giveaway",), "giveaway_count"),
}

# rate -> (numerator total, denominator total)
RATES: dict[str, tuple[str, str]] = {
    "epa_per_play": ("epa", "plays"),
    "success_rate": ("successes", "plays"),
    "dropback_rate": ("dropbacks", "plays"),
    "epa_per_dropback": ("dropback_epa", "dropbacks"),
    "dropback_success_rate": ("dropback_successes", "dropbacks"),
    "epa_per_designed_run": ("run_epa", "designed_runs"),
    "run_success_rate": ("run_successes", "designed_runs"),
    "yards_per_designed_run": ("run_yards", "designed_runs"),
    "stuff_rate": ("stuffs", "designed_runs"),
    "explosive_run_rate": ("explosive_runs", "designed_runs"),
    "explosive_pass_rate": ("explosive_passes", "dropbacks"),
    "sack_rate": ("sacks", "dropbacks"),
    "hit_or_sack_rate": ("hits_or_sacks", "dropbacks"),
    "completion_rate": ("completions", "pass_attempts"),
    "adot": ("air_yards", "air_yards_n"),
    "cpoe": ("cpoe", "cpoe_n"),
    "interception_rate": ("interceptions", "pass_attempts"),
    "fumble_recovery_rate": ("fumbles_recovered", "fumbles"),
    "havoc_rate": ("havoc_plays", "plays"),
    "early_neutral_proe": ("early_neutral_pass_oe", "early_neutral_pass_oe_n"),
    "third_down_rate": ("third_down_conversions", "third_down_attempts"),
    "fourth_down_rate": ("fourth_down_conversions", "fourth_down_attempts"),
    "leading_epa_per_play": ("leading_epa", "leading_plays"),
    "trailing_epa_per_play": ("trailing_epa", "trailing_plays"),
    "one_score_epa_per_play": ("one_score_epa", "one_score_plays"),
    "two_minute_epa_per_play": ("two_minute_epa", "two_minute_plays"),
    "neutral_seconds_per_play": ("pace_seconds", "pace_snaps"),
    # Traditional team stats. Per-game rates divide by the window's games, so
    # they need a summed frame (one game's totals alone have no `games`).
    "total_yards_per_game": ("total_yards", "games"),
    "pass_yards_per_game": ("net_pass_yards", "games"),
    "rush_yards_per_game": ("rush_yards", "games"),
    "first_downs_per_game": ("first_downs", "games"),
    "offensive_plays_per_game": ("offensive_plays", "games"),
    "sacks_per_game": ("sacks", "games"),
    "giveaways_per_game": ("giveaways", "games"),
    "yards_per_play": ("total_yards", "offensive_plays"),
    "yards_per_attempt": ("gross_pass_yards", "pass_attempts"),
    "yards_per_carry": ("rush_yards", "carries"),
    # EPA per game says the same thing as EPA per play in a unit anyone can
    # read: points added per game against an average opponent.
    "epa_per_game": ("epa", "games"),
    # Per-game volumes, used to convert an EPA gap into points per game.
    "dropbacks_per_game": ("dropbacks", "games"),
    "designed_runs_per_game": ("designed_runs", "games"),
}


def game_totals(plays: pd.DataFrame, side: str) -> pd.DataFrame:
    """One row of atoms per (game_id, team) for one side of the ball.

    `plays` must have been through `metrics.plays.prepare`.
    """
    team_column = _TEAM_COLUMN[side]
    frame = plays[plays[team_column].notna()]
    data = pd.DataFrame({"game_id": frame["game_id"].to_numpy(),
                         "team": frame[team_column].to_numpy()})
    for name, (flags, value) in TOTALS.items():
        mask = np.logical_and.reduce([frame[f].to_numpy(dtype=bool) for f in flags])
        if value is None:
            data[name] = mask.astype(float)
        else:
            data[name] = np.where(mask, frame[value].fillna(0).to_numpy(dtype=float), 0.0)
    totals = data.groupby(["game_id", "team"], sort=True).sum().reset_index()
    totals.insert(2, "side", side)
    return totals


def numeric_columns(totals: pd.DataFrame) -> list[str]:
    return [c for c in totals.columns if c not in ("game_id", "team", "side")]


def rates(summed: pd.DataFrame) -> pd.DataFrame:
    """Rates from summed atoms. Undefined rates are NaN, never 0.

    Accepts any frame carrying the TOTALS columns: one game, a window's sum
    per team, or a single league row. Identifier columns pass through.
    """
    frame = summed.copy()
    frame["fumbles_recovered"] = frame["fumbles"] - frame["fumbles_lost"]
    keep = [c for c in ("team", "side", "games") if c in frame.columns]
    out = frame[keep].copy()
    for rate, (numerator, denominator) in RATES.items():
        if denominator not in frame.columns:
            out[rate] = np.nan
            continue
        den = frame[denominator].to_numpy(dtype=float)
        num = frame[numerator].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[rate] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    # Sample sizes travel with the rates: they are what `metrics.shrink` needs
    # to know how much evidence each rate rests on.
    for sample in ("plays", "dropbacks", "designed_runs", "pass_attempts", "carries",
                   "offensive_plays", "air_yards_n", "cpoe_n", "third_down_attempts",
                   "fourth_down_attempts", "early_neutral_pass_oe_n", "pace_snaps",
                   "fumbles", "two_minute_plays", "leading_plays", "trailing_plays",
                   "one_score_plays"):
        if sample in frame.columns:
            out[sample] = frame[sample].to_numpy()
    return out
