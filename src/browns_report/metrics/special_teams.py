"""Special teams, measured by phase.

EPA on special-teams plays is recorded from the possessing team's side, so
each phase is credited to whichever club it belongs to:

* field goals and extra points -- the kicking team (`posteam`)
* punts -- the punting team is `posteam`; the return belongs to `defteam`,
  whose EPA is the negative of the punt's
* kickoffs -- nflfastR treats the *receiving* team as `posteam`, so the return
  belongs to `posteam` and coverage to `defteam` (negated)

**Field goals over expected** is makes minus the sum of `fg_prob`, the
make probability nflfastR's model assigned each attempt before the kick.

**Over league average.** Raw phase EPA is not comparable between teams,
because its league baseline is not zero: in Week 1 of 2026 the average
kickoff was worth +0.28 EPA to the receiving team and the average field goal
+0.26 to the kicker. Raw kick-return EPA therefore rewards *volume* -- a team
that gets scored on often receives more kickoffs and looks like a good return
unit. `over_average` removes that: each phase is the team's EPA minus its
attempts times the league's EPA per attempt in the same window. A unit at
exactly league quality scores zero however often it is on the field, and
every phase sums to zero across the league by construction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ST_RATES: dict[str, tuple[str, str]] = {
    "fg_rate": ("fg_made", "fg_attempts"),
    "xp_rate": ("xp_made", "xp_attempts"),
    "punt_inside20_rate": ("punts_inside20", "punts"),
    "st_epa_per_game": ("st_epa", "games"),
    "fg_over_expected_per_game": ("fg_over_expected", "games"),
}

PHASES = ("fg_epa", "xp_epa", "punt_epa", "punt_return_epa",
          "kick_return_epa", "kick_coverage_epa")

# Each phase's EPA and the count of snaps it is spread over.
PHASE_ATTEMPTS = {
    "fg_epa": "fg_attempts",
    "xp_epa": "xp_attempts",
    "punt_epa": "punts",
    "punt_return_epa": "punt_returns",
    "kick_return_epa": "kick_returns",
    "kick_coverage_epa": "kick_coverages",
}


def _credit(frame: pd.DataFrame, team_column: str, values: dict[str, pd.Series]) -> pd.DataFrame:
    data = pd.DataFrame({"game_id": frame["game_id"], "team": frame[team_column], **values})
    return data[data["team"].notna()]


def game_totals(plays: pd.DataFrame) -> pd.DataFrame:
    p = plays
    epa = p["epa"].fillna(0.0)
    fg = p["field_goal_attempt"].fillna(0).eq(1)
    xp = p["extra_point_attempt"].fillna(0).eq(1)
    punt = p["punt_attempt"].fillna(0).eq(1)
    kick = p["kickoff_attempt"].fillna(0).eq(1)
    zero = pd.Series(0.0, index=p.index)

    parts = [
        _credit(p[fg], "posteam", {
            "fg_attempts": 1.0,
            "fg_made": p.loc[fg, "field_goal_result"].eq("made").astype(float),
            "fg_expected": p.loc[fg, "fg_prob"].fillna(0.0),
            "fg_epa": epa[fg]}),
        _credit(p[xp], "posteam", {
            "xp_attempts": 1.0,
            "xp_made": p.loc[xp, "extra_point_result"].eq("good").astype(float),
            "xp_epa": epa[xp]}),
        _credit(p[punt], "posteam", {
            "punts": 1.0,
            "punts_inside20": p.loc[punt, "punt_inside_twenty"].fillna(0).astype(float),
            "punt_epa": epa[punt]}),
        _credit(p[punt], "defteam", {"punt_returns": 1.0, "punt_return_epa": -epa[punt]}),
        _credit(p[kick], "posteam", {"kick_returns": 1.0, "kick_return_epa": epa[kick]}),
        _credit(p[kick], "defteam", {"kick_coverages": 1.0, "kick_coverage_epa": -epa[kick]}),
    ]
    data = pd.concat(parts, ignore_index=True).fillna(0.0)
    totals = data.groupby(["game_id", "team"], sort=True).sum().reset_index()
    for column in ("fg_attempts", "fg_made", "fg_expected", "xp_attempts", "xp_made",
                   "punts", "punts_inside20", "punt_returns", "kick_returns",
                   "kick_coverages", *PHASES):
        if column not in totals:
            totals[column] = 0.0
    totals["st_epa"] = totals[list(PHASES)].sum(axis=1)
    totals["fg_over_expected"] = totals["fg_made"] - totals["fg_expected"]
    del zero
    return totals


def over_average(summed: pd.DataFrame, league: pd.Series) -> pd.DataFrame:
    """Each phase's EPA over league average per attempt, per team.

    `summed` is `profile.sum_window` output (one row per team, with `games`);
    `league` is the same window's summed league row. Adds `{phase}_oa`,
    `st_oa` (all phases) and `st_oa_per_game`.
    """
    out = pd.DataFrame({"team": summed["team"]})
    total = np.zeros(len(summed))
    for phase, attempts in PHASE_ATTEMPTS.items():
        league_attempts = float(league[attempts])
        per_attempt = float(league[phase]) / league_attempts if league_attempts > 0 else 0.0
        value = summed[phase].to_numpy(dtype=float) - summed[attempts].to_numpy(dtype=float) * per_attempt
        out[f"{phase}_oa"] = value
        total = total + value
    out["st_oa"] = total
    games = summed["games"].to_numpy(dtype=float)
    out["st_oa_per_game"] = np.where(games > 0, total / np.where(games > 0, games, 1), np.nan)
    return out


def rates(summed: pd.DataFrame) -> pd.DataFrame:
    keep = [c for c in ("team", "games") if c in summed.columns]
    out = summed[keep].copy()
    for rate, (numerator, denominator) in ST_RATES.items():
        den = summed[denominator].to_numpy(dtype=float)
        num = summed[numerator].to_numpy(dtype=float)
        out[rate] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    for phase in PHASES:
        out[f"{phase}_per_game"] = np.where(
            summed["games"] > 0, summed[phase] / summed["games"].where(summed["games"] > 0, 1), np.nan)
    for count in ("fg_attempts", "fg_made", "xp_attempts", "punts", "punt_returns",
                  "kick_returns", "kick_coverages", "st_epa", "fg_over_expected"):
        if count in summed.columns:
            out[count] = summed[count].to_numpy()
    return out
