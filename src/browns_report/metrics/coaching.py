"""Coaching decisions and discipline.

* **Penalties** are charged to `penalty_team`, whichever side of the ball
  committed them. Accepted penalties only (`penalty == 1`).
* **Fourth-down decisions** are every fourth-down snap that was a real choice:
  go (a scrimmage play, fakes included), punt, or field-goal try. A snap wiped
  out by a pre-snap penalty is not a decision; the replayed down is.
  *Short* is 2 yards or fewer to go.

No expected-go-rate model yet: these are the decisions as made. Whether a
coach goes *more than he should* needs a win-probability model and belongs
with the projections.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SHORT_YARDS = 2

COACHING_RATES: dict[str, tuple[str, str]] = {
    "penalties_per_game": ("penalties", "games"),
    "penalty_yards_per_game": ("penalty_yards", "games"),
    "fourth_down_go_rate": ("fourth_goes", "fourth_decisions"),
    "short_fourth_down_go_rate": ("short_fourth_goes", "short_fourth_decisions"),
}


def _flag(frame: pd.DataFrame, column: str) -> pd.Series:
    return frame[column].fillna(0).astype(float).eq(1)


def game_totals(plays: pd.DataFrame) -> pd.DataFrame:
    p = plays
    penalized = p[_flag(p, "penalty") & p["penalty_team"].notna()]
    penalties = pd.DataFrame({
        "game_id": penalized["game_id"], "team": penalized["penalty_team"],
        "penalties": 1.0, "penalty_yards": penalized["penalty_yards"].fillna(0.0)})

    fourth = p[p["down"].eq(4) & p["posteam"].notna()]
    go = fourth["is_scrimmage"].astype(bool)
    kick = _flag(fourth, "punt_attempt") | _flag(fourth, "field_goal_attempt")
    decision = go | kick
    short = fourth["ydstogo"] <= SHORT_YARDS
    decisions = pd.DataFrame({
        "game_id": fourth["game_id"], "team": fourth["posteam"],
        "fourth_decisions": decision.astype(float),
        "fourth_goes": go.astype(float),
        "short_fourth_decisions": (decision & short).astype(float),
        "short_fourth_goes": (go & short).astype(float)})

    data = pd.concat([penalties, decisions], ignore_index=True).fillna(0.0)
    columns = ["penalties", "penalty_yards", "fourth_decisions", "fourth_goes",
               "short_fourth_decisions", "short_fourth_goes"]
    if data.empty:
        return pd.DataFrame(columns=["game_id", "team", *columns])
    return data.groupby(["game_id", "team"], sort=True)[columns].sum().reset_index()


def rates(summed: pd.DataFrame) -> pd.DataFrame:
    keep = [c for c in ("team", "games") if c in summed.columns]
    out = summed[keep].copy()
    for rate, (numerator, denominator) in COACHING_RATES.items():
        den = summed[denominator].to_numpy(dtype=float)
        num = summed[numerator].to_numpy(dtype=float)
        out[rate] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    for sample in ("fourth_decisions", "short_fourth_decisions", "penalties"):
        if sample in summed.columns:
            out[sample] = summed[sample].to_numpy()
    return out
