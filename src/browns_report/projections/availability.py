"""How much of a team's usual playing time is ruled out, week by week.

A season-long rating carries how good a team is. It cannot carry who is
available on Sunday, which is the one thing the handoff found worth adding to
a rating that already knows quality. The quarterback is already in the
projection by name; this is everybody else.

The figure is snaps, not names: each player ruled out is counted by the share
of his unit's snaps he had been taking, so losing a every-down left tackle
weighs more than losing a rotational end. Doubtful counts at the rate doubtful
players have actually missed; questionable is left out, because most of them
play.

Train and serve read the same source: nflverse's weekly injury file, which a
live build fetches for the current week. What a live build cannot have is the
inactive list, which is published 90 minutes before kickoff and lands in that
file later, so a Friday build sees fewer players ruled out than this does on a
finished week. That gap is the reason to measure before believing it.

**Result: the nearest miss so far, and not adopted.** Pre-registered in
`scripts/experiments/availability_features.py` (committed f0a52ef, before it
ran). One number, the two sides' missing snaps against each other, took
held-out spread error on 2016-2025 from 10.0163 to 9.9965: -0.0198 with a
paired standard error of 0.0111, so z 1.78 against a bar of 2. Splitting
offense from defense was worse than either (10.4222 in the tuning window
against 10.4119 for the single number).

That is the largest gain any candidate here has produced, and it would leave
the model 0.023 from the closing line's 9.9736. The bar was set before the
result for exactly this case, so nothing is adopted and nothing is re-cut to
reach it. What would settle it is more games, not more variants. Whoever runs
that must first check what a Friday build actually sees, because training
read each week's finished injury file, and the inactive list lands in it
after kickoff.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

RULED_OUT = ("Out", "Injured Reserve")
# How often a player listed doubtful has played, from the report's own base
# rates work: counted at what he is likely to miss rather than all or nothing.
DOUBTFUL_WEIGHT = 0.85
# Games of snap history behind a player's usual share.
RECENT_GAMES = 5


@dataclass
class Missing:
    """Per season, week and team: the share of snaps ruled out."""

    frame: pd.DataFrame        # season, week, team, offense_out, defense_out

    def edge(self, games: pd.DataFrame) -> dict[str, np.ndarray]:
        """Per game, each side's missing snaps and the difference between them.

        Keys are built as plain Python values on both sides. The injury file's
        season arrives as a nullable integer and its week as a float, and a
        lookup by a numpy int32 against those silently returned the default:
        half the games read as nobody missing, which halved the feature before
        anybody measured it.
        """
        keyed = {}
        for row in self.frame.itertuples(index=False):
            keyed[(int(row.season), int(row.week), str(row.team))] = (float(row.offense_out),
                                                                     float(row.defense_out))
        out = {}
        for side in ("home", "away"):
            for position, unit in enumerate(("offense", "defense")):
                values = [keyed.get((int(s), int(w), str(t)), (0.0, 0.0))[position]
                          for s, w, t in zip(games["season"], games["week"],
                                             games[f"{side}_team"])]
                out[f"{side}_{unit}"] = np.nan_to_num(np.array(values, dtype=float))
        # An away team missing more of its snaps is an edge to the home team.
        out["offense_edge"] = out["away_offense"] - out["home_offense"]
        out["defense_edge"] = out["away_defense"] - out["home_defense"]
        out["edge"] = out["offense_edge"] + out["defense_edge"]
        return out


def usual_share(snaps: pd.DataFrame) -> pd.DataFrame:
    """Each player's share of his unit's snaps over his recent games.

    Two columns per unit: `usual` counts only weeks before the one in the row,
    and `recent` includes it. A player ruled out has no snap row that week at
    all, so what he is worth is read from `recent` in the last week he played,
    which is as-of by construction.
    """
    frame = snaps[["season", "week", "team", "pfr_player_id", "offense_pct", "defense_pct"]].copy()
    frame["week"] = pd.to_numeric(frame["week"], errors="coerce").astype(float)
    frame["season"] = pd.to_numeric(frame["season"], errors="coerce").astype("Int64")
    frame = frame.dropna(subset=["week", "season"])
    frame = frame.sort_values(["pfr_player_id", "season", "week"], kind="mergesort")
    for unit in ("offense", "defense"):
        column = f"{unit}_pct"
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
        if frame[column].max() > 1.5:                      # published as percentages
            frame[column] = frame[column] / 100.0
        by_player = frame.groupby(["pfr_player_id", "season"])[column]
        frame[f"{unit}_recent"] = by_player.transform(
            lambda s: s.rolling(RECENT_GAMES, min_periods=1).mean())
        frame[f"{unit}_usual"] = by_player.transform(
            lambda s: s.shift().rolling(RECENT_GAMES, min_periods=1).mean())
    return frame


def missing(injuries: pd.DataFrame, snaps: pd.DataFrame, players: pd.DataFrame) -> Missing:
    """Snap share ruled out, per team and week.

    `injuries` is nflverse's weekly file, `snaps` its snap counts, `players`
    the id crosswalk: injuries are keyed by gsis id and snaps by Pro Football
    Reference's, so nothing joins without it.
    """
    shares = usual_share(snaps)
    crosswalk = players[["gsis_id", "pfr_id"]].dropna().drop_duplicates("pfr_id")
    shares = shares.merge(crosswalk, left_on="pfr_player_id", right_on="pfr_id", how="inner")
    shares = shares[["season", "week", "gsis_id", "offense_recent", "defense_recent"]]
    shares = shares.sort_values("week", kind="mergesort")

    rows = injuries[["season", "week", "team", "gsis_id", "report_status"]].copy()
    rows["week"] = pd.to_numeric(rows["week"], errors="coerce").astype(float)
    rows["season"] = pd.to_numeric(rows["season"], errors="coerce").astype("Int64")
    rows = rows[rows["gsis_id"].notna() & rows["week"].notna() & rows["season"].notna()]
    status = rows["report_status"].where(rows["report_status"].astype(str) != "nan")
    rows = rows.assign(weight=np.where(status.isin(RULED_OUT), 1.0,
                                       np.where(status.eq("Doubtful"), DOUBTFUL_WEIGHT, 0.0)))
    rows = rows[rows["weight"] > 0].sort_values("week", kind="mergesort")
    if rows.empty:
        return Missing(frame=pd.DataFrame(columns=["season", "week", "team",
                                                   "offense_out", "defense_out"]))

    # The last week he played before this one: never the week itself, which he
    # is being ruled out of.
    joined = pd.merge_asof(rows, shares, on="week", by=["season", "gsis_id"],
                           direction="backward", allow_exact_matches=False)
    for unit in ("offense", "defense"):
        joined[f"{unit}_lost"] = joined[f"{unit}_recent"].fillna(0.0) * joined["weight"]
    totals = (joined.groupby(["season", "week", "team"])[["offense_lost", "defense_lost"]].sum()
              .reset_index()
              .rename(columns={"offense_lost": "offense_out", "defense_lost": "defense_out"}))
    return Missing(frame=totals)
