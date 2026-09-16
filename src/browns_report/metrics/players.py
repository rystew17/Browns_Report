"""Per-player figures: computed where we can check them, sourced where we cannot.

Two halves, kept apart on purpose.

**Computed.** Efficiency comes from the pitch-by-pitch equivalent -- the play
rows themselves -- summed per player and then divided, the same rule the team
metrics follow. A passer's EPA per dropback, a receiver's EPA per target, a
back's yards per carry and success rate all trace to plays we can point at,
and a network test reproduces nflverse's published per-player totals from the
same rows.

**Sourced.** Tackles, pass breakups and forced fumbles are credited by the
official scorer, and the play-by-play columns this report carries do not name
every tackler, so those come from nflverse's published player stats rather
than being half-derived here. Next Gen Stats (time to throw, separation,
rush yards over expected) and Pro Football Reference's advanced charting
(pressures, coverage allowed) are shown as published, labeled with their
source, and joined by id: `player_gsis_id` for NGS, `pfr_player_id` through
the player crosswalk for PFR. Never by name -- names matched 95.5% and
collided on four pairs in one season.

PFR's 2026 files were nearly empty when this was written (four teams), so
anything built on them is absent rather than wrong, and the card says so.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ROLE_ID = {"passing": "passer_player_id", "rushing": "rusher_player_id",
           "receiving": "receiver_player_id"}

# name -> (flags that must all be true, value column or None to count)
PASSING_TOTALS = {
    "dropbacks": (("is_dropback",), None),
    "dropback_epa": (("is_dropback",), "qb_epa"),
    "attempts": (("is_pass_attempt",), None),
    "completions": (("is_completion",), None),
    "pass_yards": (("is_completion",), "yards_gained"),
    "air_yards": (("has_air_yards",), "air_yards"),
    "air_yards_n": (("has_air_yards",), None),
    "cpoe": (("has_cpoe",), "cpoe"),
    "cpoe_n": (("has_cpoe",), None),
    "sacks": (("is_sack",), None),
    "interceptions": (("is_interception",), None),
    "explosive_passes": (("is_explosive_pass",), None),
    "pass_first_downs": (("is_pass_attempt", "has_first_down"), None),
}

RUSHING_TOTALS = {
    "carries": (("is_carry",), None),
    "rush_yards": (("is_carry",), "yards_gained"),
    "rush_epa": (("is_designed_run",), "epa"),
    "designed_runs": (("is_designed_run",), None),
    "run_successes": (("is_designed_run",), "success"),
    "stuffs": (("is_stuff",), None),
    "explosive_runs": (("is_explosive_run",), None),
    "rush_first_downs": (("is_carry", "has_first_down"), None),
}

RECEIVING_TOTALS = {
    "targets": (("is_pass_attempt",), None),
    "receptions": (("is_completion",), None),
    "receiving_yards": (("is_completion",), "yards_gained"),
    "receiving_air_yards": (("has_air_yards",), "air_yards"),
    "yards_after_catch": (("is_completion",), "yards_after_catch"),
    "target_epa": (("is_pass_attempt",), "epa"),
    "receiving_successes": (("is_pass_attempt",), "success"),
    "explosive_receptions": (("is_explosive_pass",), None),
    "receiving_first_downs": (("is_completion", "has_first_down"), None),
}

TOTALS = {"passing": PASSING_TOTALS, "rushing": RUSHING_TOTALS,
          "receiving": RECEIVING_TOTALS}

RATES = {
    "passing": {
        "epa_per_dropback": ("dropback_epa", "dropbacks"),
        "completion_rate": ("completions", "attempts"),
        "yards_per_attempt": ("pass_yards", "attempts"),
        "adot": ("air_yards", "air_yards_n"),
        "cpoe": ("cpoe", "cpoe_n"),
        "sack_rate": ("sacks", "dropbacks"),
        "interception_rate": ("interceptions", "attempts"),
        "explosive_pass_rate": ("explosive_passes", "dropbacks"),
        "first_down_rate": ("pass_first_downs", "attempts"),
    },
    "rushing": {
        "yards_per_carry": ("rush_yards", "carries"),
        "epa_per_designed_run": ("rush_epa", "designed_runs"),
        "run_success_rate": ("run_successes", "designed_runs"),
        "stuff_rate": ("stuffs", "designed_runs"),
        "explosive_run_rate": ("explosive_runs", "designed_runs"),
        "first_down_rate": ("rush_first_downs", "carries"),
    },
    "receiving": {
        "epa_per_target": ("target_epa", "targets"),
        "catch_rate": ("receptions", "targets"),
        "yards_per_target": ("receiving_yards", "targets"),
        "yards_per_reception": ("receiving_yards", "receptions"),
        "adot": ("receiving_air_yards", "targets"),
        "yac_per_reception": ("yards_after_catch", "receptions"),
        "success_rate": ("receiving_successes", "targets"),
        "explosive_rate": ("explosive_receptions", "targets"),
        "first_down_rate": ("receiving_first_downs", "targets"),
    },
}

# A rate needs this much work behind it before it is ranked against other
# players. Per team game, not per season: a fixed season figure (40 dropbacks)
# left five of thirty-seven passers qualified in week 1 and ranked nobody who
# had actually played. The floor keeps a one-game sample from qualifying on a
# handful of snaps.
QUALIFIERS = {
    "passing": ("dropbacks", 10.0, 8),
    "rushing": ("carries", 6.0, 5),
    "receiving": ("targets", 3.0, 3),
}


def qualifier_for(role: str, games: float | int | None) -> tuple[str, float]:
    """The column and minimum for a role, scaled to the games played."""
    column, per_game, floor = QUALIFIERS[role]
    played = 1 if games is None or not games or games != games else float(games)
    return column, max(float(floor), per_game * played)


def game_totals(plays: pd.DataFrame, role: str) -> pd.DataFrame:
    """One row of atoms per (game_id, player) for one role."""
    id_column = ROLE_ID[role]
    frame = plays[plays[id_column].notna()]
    data = pd.DataFrame({"game_id": frame["game_id"].to_numpy(),
                         "player_id": frame[id_column].to_numpy(),
                         "team": frame["posteam"].to_numpy()})
    for name, (flags, value) in TOTALS[role].items():
        mask = np.logical_and.reduce([frame[f].to_numpy(dtype=bool) for f in flags])
        data[name] = (mask.astype(float) if value is None
                      else np.where(mask, frame[value].fillna(0).to_numpy(dtype=float), 0.0))
    return data.groupby(["game_id", "player_id", "team"], sort=True).sum().reset_index()


def sum_games(totals: pd.DataFrame, game_ids) -> pd.DataFrame:
    """Sum a role's atoms over a set of games, per player."""
    chosen = totals[totals["game_id"].isin(set(game_ids))]
    if chosen.empty:
        return chosen.drop(columns=["game_id"], errors="ignore")
    numeric = [c for c in chosen.columns if c not in ("game_id", "player_id", "team")]
    summed = chosen.groupby(["player_id", "team"], sort=True)[numeric].sum().reset_index()
    summed["games"] = chosen.groupby(["player_id", "team"], sort=True)["game_id"].nunique().to_numpy()
    return summed


def rates(summed: pd.DataFrame, role: str) -> pd.DataFrame:
    """Rates from summed atoms; undefined rates are NaN, never zero."""
    if summed.empty:
        return summed
    out = summed[[c for c in ("player_id", "team", "games") if c in summed.columns]].copy()
    for rate, (numerator, denominator) in RATES[role].items():
        den = summed[denominator].to_numpy(dtype=float)
        num = summed[numerator].to_numpy(dtype=float)
        out[rate] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    for column in summed.columns:
        if column not in out.columns and column not in ("player_id", "team"):
            out[column] = summed[column].to_numpy()
    return out


def shares(receiving: pd.DataFrame) -> pd.DataFrame:
    """Target and air-yards share within a player's own team."""
    if receiving.empty:
        return receiving
    out = receiving.copy()
    for column, source in (("target_share", "targets"),
                           ("air_yards_share", "receiving_air_yards")):
        totals = out.groupby("team")[source].transform("sum")
        out[column] = out[source].where(totals > 0) / totals.where(totals > 0)
    # WOPR, as nflverse defines it: 1.5 x target share + 0.7 x air-yards share.
    out["wopr"] = 1.5 * out["target_share"].fillna(0) + 0.7 * out["air_yards_share"].fillna(0)
    return out


def qualified(frame: pd.DataFrame, role: str) -> pd.Series:
    """Who has done enough for his rate to be ranked, given games played."""
    if frame.empty:
        return pd.Series(dtype=bool)
    games = frame["games"] if "games" in frame.columns else None
    typical = float(games.median()) if games is not None and len(games) else 1.0
    column, minimum = qualifier_for(role, typical)
    if column not in frame.columns:
        return pd.Series(False, index=frame.index)
    return frame[column] >= minimum


def percentiles(frame: pd.DataFrame, metrics, role: str,
                higher_is_better: dict[str, bool] | None = None) -> pd.DataFrame:
    """Percentile within the qualified field, 0-100, per metric.

    Ranked among players who cleared the role's qualifier, so a receiver with
    three targets is not compared with one who has forty.
    """
    if frame.empty:
        return frame
    better = higher_is_better or {}
    out = frame[[c for c in ("player_id", "team") if c in frame.columns]].copy()
    eligible = qualified(frame, role)
    for metric in metrics:
        if metric not in frame.columns:
            continue
        values = frame[metric].where(eligible)
        ranked = values.rank(pct=True, ascending=better.get(metric, True)) * 100
        out[f"{metric}_pct"] = ranked
    return out


# True: higher is better. False: lower is better. None: no good direction, so
# never ranked -- a deep average target depth is neither good nor bad.
DIRECTIONS: dict[str, bool | None] = {
    # passing
    "epa_per_dropback": True, "completion_rate": True, "yards_per_attempt": True,
    "cpoe": True, "adot": None, "sack_rate": False, "interception_rate": False,
    "explosive_pass_rate": True, "first_down_rate": True, "avg_time_to_throw": None,
    # rushing
    "yards_per_carry": True, "epa_per_designed_run": True, "run_success_rate": True,
    "stuff_rate": False, "explosive_run_rate": True, "efficiency": None,
    # receiving
    "epa_per_target": True, "catch_rate": True, "yards_per_target": True,
    "yards_per_reception": True, "yac_per_reception": True, "success_rate": True,
    "explosive_rate": True, "wopr": True, "target_share": None,
    "air_yards_share": None, "avg_separation": True,
    # published counting stats, ranked against position peers
    "def_sacks": True, "def_tackles_for_loss": True, "def_qb_hits": True,
    "def_interceptions": True, "def_pass_defended": True, "def_fumbles_forced": True,
    "tackles": True, "passing_yards": True, "rushing_yards": True,
    "receiving_yards": True, "receptions": True, "passing_tds": True,
    "rushing_tds": True, "receiving_tds": True,
}


def rank_within_position(frame: pd.DataFrame, metrics, *, position_column: str = "unit",
                         eligible: pd.Series | None = None) -> pd.DataFrame:
    """Rank each metric among players at the same position, 1 best.

    Returns `{metric}_rank` and `{metric}_of` (how many were ranked), so a
    figure can be printed as "3rd of 41" rather than floating free. Metrics
    with no good direction are skipped; a player below the workload minimum
    is not ranked at all rather than ranked last.
    """
    if frame is None or frame.empty:
        return pd.DataFrame()
    out = frame[[c for c in ("player_id", "team", position_column) if c in frame.columns]].copy()
    mask = pd.Series(True, index=frame.index) if eligible is None else eligible.reindex(frame.index).fillna(False)
    for metric in metrics:
        direction = DIRECTIONS.get(metric)
        if direction is None or metric not in frame.columns:
            continue
        values = frame[metric].where(mask)
        grouped = values.groupby(frame[position_column])
        out[f"{metric}_rank"] = grouped.rank(ascending=not direction, method="min")
        out[f"{metric}_of"] = grouped.transform(lambda s: s.notna().sum())
    return out


def published_totals(player_week: pd.DataFrame, game_ids, columns) -> pd.DataFrame:
    """Counting stats as nflverse publishes them, summed over the games.

    Used for what the play rows this report carries cannot support: tackles,
    pass breakups, forced fumbles, kicking and punting.
    """
    rows = player_week[player_week["game_id"].isin(set(game_ids))]
    if rows.empty:
        return pd.DataFrame(columns=["player_id", "team", *columns])
    present = [c for c in columns if c in rows.columns]
    summed = rows.groupby(["player_id", "team"], sort=True)[present].sum().reset_index()
    names = rows.drop_duplicates("player_id").set_index("player_id")
    summed["player"] = summed["player_id"].map(names["player_display_name"])
    summed["position"] = summed["player_id"].map(names["position"])
    return summed


def next_gen(frame: pd.DataFrame, *, season: int, weeks=None) -> pd.DataFrame:
    """Next Gen Stats rows for a season, joined later by `player_gsis_id`.

    `week == 0` is the season-to-date row; weekly rows are 1 and up. NGS only
    covers players who met its own qualifier, so a missing player is missing
    data rather than a zero.
    """
    if frame.empty:
        return frame
    rows = frame[frame["season"] == season]
    rows = rows[rows["week"] == 0] if weeks is None else rows[rows["week"].isin(set(weeks))]
    return rows.copy()


def pfr_advanced(frame: pd.DataFrame, game_ids, crosswalk: pd.DataFrame) -> pd.DataFrame:
    """PFR charting summed over the games, keyed by gsis id.

    Their 2026 files covered four teams when this was written; an absent
    player means the charting has not been published, not a zero.
    """
    if frame.empty:
        return pd.DataFrame()
    rows = frame[frame["game_id"].isin(set(game_ids))]
    if rows.empty:
        return pd.DataFrame()
    numeric = rows.select_dtypes("number").columns.difference(["season", "week"])
    summed = rows.groupby("pfr_player_id", sort=True)[list(numeric)].sum().reset_index()
    ids = crosswalk[["pfr_id", "gsis_id"]].dropna().drop_duplicates("pfr_id")
    return summed.merge(ids, left_on="pfr_player_id", right_on="pfr_id", how="left")
