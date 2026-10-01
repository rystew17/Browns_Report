"""Quarterback ratings: the largest single gain in the projection work.

A binary "this team changed quarterbacks" penalty was worth 3 points against
Elo, which is what made the quarterback worth modelling properly -- that flag
treats a Pro Bowl backup and a practice-squad call-up the same. Each passer
instead carries a rating in EPA per dropback above league, and a game's
figures are:

* `adjustment` -- each starter against the quarterback his team *usually*
  starts. Team strength (Elo) already prices the usual starter in, so what a
  projection needs is how far today's man sits from him.
* `gap` -- the two starters' ratings against each other.
* `total` -- the two ratings summed, for the totals model.

Held out on 2018-2025, adding these to Elo took spread error from 10.20 to
10.10 -- a quarter of the gap to the closing line -- and the sum took total
error from 10.66 to 10.55.

**An unknown quarterback is not average.** Measured on 2010-2025, a career
first start runs 0.170 EPA per dropback below league, rising with experience
(`EXPERIENCE_PRIOR`). A rating starts from that prior and earns its way off it,
weighted by `prior_dropbacks`. Some of the rise is survivorship -- quarterbacks
who are bad do not reach forty starts -- which is exactly why the prior is
indexed on starts rather than assumed flat.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# (fewer than this many *prior* starts, EPA per dropback against league).
# Measured on 2010-2025 play-by-play by career start number: a 1st start,
# 2nd-3rd, 4th-8th, 9th-16th, 17th-40th, 41st on. The walk counts starts made
# *before* a game, so "4th-8th start" is fewer than 8 prior starts -- an
# off-by-one worth spelling out, because it was made once transcribing this.
EXPERIENCE_PRIOR = (
    (1, -0.170),
    (3, -0.121),
    (8, -0.086),
    (16, -0.068),
    (40, 0.010),
)
VETERAN_PRIOR = 0.044
# Re-measured 2026-09-30 on 2010-2025 (scripts/experiments/experience_prior.py),
# because a recorded explanation decays: every bucket came back within 0.02 of
# the figures above, the widest being the 17th-40th start at -0.008 against
# +0.010. Nothing to change. First starts of the last five seasons ran -0.212,
# worse than the -0.170 here, on 59 games: too few to move it on.

# How much last season's league EPA per dropback counts toward this season's
# baseline, in dropbacks: about one week of league passing. Chosen before the
# held-out comparison was run, not tuned on it.
LEAGUE_PRIOR_DROPBACKS = 1200.0


@dataclass(frozen=True)
class QuarterbackParams:
    decay: float = 0.995          # per game a rating's evidence ages
    carry: float = 0.70           # share of evidence that survives an offseason
    prior_dropbacks: float = 150  # how much evidence the experience prior is worth
    usual_decay: float = 0.90     # how slowly a team's "usual starter" moves


def experience_prior(starts: int) -> float:
    for limit, value in EXPERIENCE_PRIOR:
        if starts < limit:
            return value
    return VETERAN_PRIOR


@dataclass
class QuarterbackWalk:
    home_rating: np.ndarray
    away_rating: np.ndarray
    home_usual: np.ndarray
    away_usual: np.ndarray
    home_starter: np.ndarray
    away_starter: np.ndarray
    ratings: dict[str, float]
    starts: dict[str, int]

    @property
    def adjustment(self) -> np.ndarray:
        """Home starter's distance from home's usual, minus the same for away."""
        return (self.home_rating - self.home_usual) - (self.away_rating - self.away_usual)

    @property
    def gap(self) -> np.ndarray:
        return self.home_rating - self.away_rating

    @property
    def total(self) -> np.ndarray:
        return self.home_rating + self.away_rating


def walk(games: pd.DataFrame, passers: pd.DataFrame,
         params: QuarterbackParams = QuarterbackParams()) -> QuarterbackWalk:
    n = len(games)
    home, away = games["home_team"].to_numpy(), games["away_team"].to_numpy()
    season = games["season"].to_numpy()
    finished = games["finished"].to_numpy(dtype=bool)
    game_ids = games["game_id"].to_numpy()
    home_qb = games["home_qb_id"].to_numpy(dtype=object)
    away_qb = games["away_qb_id"].to_numpy(dtype=object)

    by_game = {gid: rows for gid, rows in passers.groupby("game_id", sort=False)}

    evidence: dict[str, float] = {}      # decayed EPA above league
    dropbacks: dict[str, float] = {}     # decayed dropbacks
    starts: dict[str, int] = {}
    last_season: dict[str, int] = {}
    usual: dict[str, float] = {}
    last_starter: dict[str, str] = {}
    # The league baseline a passer is measured against, as of each game: this
    # season's games so far, leaning on last season's average early on. A
    # whole-season average read weeks that had not been played yet.
    league_epa: dict[int, float] = {}
    league_dropbacks: dict[int, float] = {}

    def league_average(year: int) -> float:
        db = league_dropbacks.get(year - 1, 0.0)
        prior = league_epa.get(year - 1, 0.0) / db if db else 0.0
        return ((league_epa.get(year, 0.0) + LEAGUE_PRIOR_DROPBACKS * prior)
                / (league_dropbacks.get(year, 0.0) + LEAGUE_PRIOR_DROPBACKS))

    out = {name: np.zeros(n) for name in ("home_rating", "away_rating", "home_usual", "away_usual")}
    starters = {"home": np.empty(n, dtype=object), "away": np.empty(n, dtype=object)}

    def rating(qb: str) -> float:
        prior = experience_prior(starts.get(qb, 0))
        return ((evidence.get(qb, 0.0) + params.prior_dropbacks * prior)
                / (dropbacks.get(qb, 0.0) + params.prior_dropbacks))

    for i in range(n):
        year = int(season[i])
        slots = []
        for side, team, listed in (("home", home[i], home_qb[i]), ("away", away[i], away_qb[i])):
            # Starters are published only for the coming week; beyond that a
            # team is assumed to start whoever it started last.
            qb = listed if isinstance(listed, str) and listed else last_starter.get(team)
            starters[side][i] = qb
            if qb is not None and qb in last_season and last_season[qb] != year:
                # .get: a starter from before play-by-play has starts but no evidence.
                evidence[qb] = evidence.get(qb, 0.0) * params.carry
                dropbacks[qb] = dropbacks.get(qb, 0.0) * params.carry
            if qb is not None:
                last_season[qb] = year
            value = rating(qb) if qb is not None else experience_prior(0)
            typical = usual.get(team, value)
            out[f"{side}_rating"][i] = value
            out[f"{side}_usual"][i] = typical
            slots.append((team, qb, value))
        if not finished[i]:
            continue
        for team, qb, value in slots:
            usual[team] = (value if team not in usual
                           else params.usual_decay * usual[team] + (1 - params.usual_decay) * value)
            if qb is not None:
                starts[qb] = starts.get(qb, 0) + 1
                last_starter[team] = qb
        rows = by_game.get(game_ids[i])
        if rows is None:
            continue
        league_epa[year] = league_epa.get(year, 0.0) + float(rows["qb_epa"].sum())
        league_dropbacks[year] = league_dropbacks.get(year, 0.0) + float(rows["dropbacks"].sum())
        baseline = league_average(year)
        for row in rows.itertuples(index=False):
            qb = row.passer_player_id
            evidence[qb] = params.decay * evidence.get(qb, 0.0) + (row.qb_epa - baseline * row.dropbacks)
            dropbacks[qb] = params.decay * dropbacks.get(qb, 0.0) + row.dropbacks

    return QuarterbackWalk(
        home_rating=out["home_rating"], away_rating=out["away_rating"],
        home_usual=out["home_usual"], away_usual=out["away_usual"],
        home_starter=starters["home"], away_starter=starters["away"],
        ratings={qb: rating(qb) for qb in set(evidence) | set(starts)},
        starts=dict(starts))
