"""A possession-by-possession game simulation: the candidate model for the
*shape* of outcomes, where the drive-rating test showed the drive grain adds
nothing to the mean.

The Guardians handoff's principle: when the rules make a team stop scoring
because of the score, model the rate and let a simulation apply the rules.
Football's version is game script -- a team ahead late runs the clock, a team
behind throws and takes risks -- so a drive's outcome and its volume are drawn
from what drives in that *state* have done:

    state = phase (first half, third quarter, fourth quarter and overtime)
          x the offense's score margin (<= -9, -8..-1, 0, 1..8, >= 9)

The simulation is anchored to the game model. Each team's drive outcomes are
exponentially tilted until the points its own drives are expected to score,
over the league's usual mix of states, plus what its defense usually adds
(return touchdowns and safeties, from the league table), equal what the game
model projects for it. What the
simulation adds is the distribution around that: how often a total lands over
a line, how script moves each team's passing and running volume.

Simplifications, stated rather than hidden:

* A game's drive count is drawn from recent games and split between the teams
  in turn; the clock is the drive index, not seconds.
* A tie after regulation plays sudden-death overtime drives in turn, up to
  four; still tied, a field goal decides it, to a side weighted by the teams'
  strength. Neither the rule changes to overtime possession nor real ties
  (about 0.3% of games) are modelled.
* Volume is each state's mean dropbacks and runs, not a draw.

Every table is fitted on drives from seasons before the game's, so nothing a
simulation reads comes from the game or anything after it.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

PHASES = 3                               # first half, third quarter, fourth quarter on
MARGIN_EDGES = (-8.5, -0.5, 0.5, 8.5)    # <= -9 | -8..-1 | 0 | 1..8 | >= 9
STATES = PHASES * (len(MARGIN_EDGES) + 1)
SIMULATIONS = 4000
# Seasons of drives each table is fitted on: recent enough to follow the rules
# of the era (the extra point moved in 2015, kickoffs in 2024).
TABLE_SEASONS = 5
# Pseudo-drives of the league-wide outcome mix blended into each state, so a
# rare state (overtime while trailing by 9) is not read off a handful of drives.
SMOOTHING_DRIVES = 20.0
MAX_OVERTIME_DRIVES = 4


def phase_of_quarter(qtr: np.ndarray) -> np.ndarray:
    return np.where(qtr <= 2, 0, np.where(qtr == 3, 1, 2))


def margin_bucket(diff: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.asarray(MARGIN_EDGES), np.asarray(diff, dtype=float))


def state_index(phase: np.ndarray, diff: np.ndarray) -> np.ndarray:
    return np.asarray(phase) * (len(MARGIN_EDGES) + 1) + margin_bucket(diff)


@dataclass
class Tables:
    values: np.ndarray       # the net points a drive can end on, sorted
    probs: np.ndarray        # (STATES, len(values))
    weights: np.ndarray      # (STATES,) how often drives start in each state
    dropbacks: np.ndarray    # (STATES,) mean per drive
    rushes: np.ndarray       # (STATES,)
    drives: np.ndarray       # drives per game, as played, to draw from

    @classmethod
    def fit(cls, rows: pd.DataFrame) -> "Tables":
        """From drive rows (`drives.drive_table`) of earlier seasons."""
        rows = rows[rows["qtr"].notna() & rows["score_differential"].notna()]
        points = rows["points"].round().astype(int).to_numpy()
        values = np.unique(points)
        column = np.searchsorted(values, points)
        state = state_index(phase_of_quarter(rows["qtr"].to_numpy()),
                            rows["score_differential"].to_numpy())
        counts = np.zeros((STATES, len(values)))
        np.add.at(counts, (state, column), 1.0)
        overall = counts.sum(axis=0) / counts.sum()
        probs = (counts + SMOOTHING_DRIVES * overall) / (counts.sum(axis=1, keepdims=True)
                                                         + SMOOTHING_DRIVES)
        per_state = np.bincount(state, minlength=STATES).astype(float)

        def mean_by_state(column_name):
            sums = np.bincount(state, weights=rows[column_name].to_numpy(dtype=float),
                               minlength=STATES)
            overall_mean = sums.sum() / per_state.sum()
            return (sums + SMOOTHING_DRIVES * overall_mean) / (per_state + SMOOTHING_DRIVES)

        return cls(values=values.astype(float), probs=probs,
                   weights=per_state / per_state.sum(),
                   dropbacks=mean_by_state("dropbacks"), rushes=mean_by_state("rushes"),
                   drives=rows.groupby("game_id").size().to_numpy(dtype=int))

    @property
    def mean_drives(self) -> float:
        return float(self.drives.mean())

    @property
    def defensive_points(self) -> float:
        """Points per opposing drive a defense scores, league-wide."""
        return float(self.weights @ (self.probs @ np.maximum(-self.values, 0.0)))

    def tilted(self, scored_per_drive: float) -> np.ndarray:
        """Outcome probabilities per state, tilted so a team's own drives score
        `scored_per_drive` points each over the league's usual mix of states.

        The target is what the offense scores, not the net: a team's final
        score also holds its defense's return touchdowns, which are added
        separately, and matching the net over-shot every projected total by
        about four points."""
        scored = np.maximum(self.values, 0.0)

        def mix_mean(theta):
            p = self.probs * np.exp(theta * self.values)[None, :]
            p /= p.sum(axis=1, keepdims=True)
            return float(self.weights @ (p @ scored)), p
        low, high = -2.0, 2.0
        for _ in range(60):
            mid = (low + high) / 2
            if mix_mean(mid)[0] < scored_per_drive:
                low = mid
            else:
                high = mid
        return mix_mean((low + high) / 2)[1]


@dataclass
class GameSimulation:
    home_points: np.ndarray    # one per simulation
    away_points: np.ndarray
    home_dropbacks: float      # expected, over simulations
    home_rushes: float
    away_dropbacks: float
    away_rushes: float

    @property
    def margin(self) -> np.ndarray:
        return self.home_points - self.away_points

    @property
    def total(self) -> np.ndarray:
        return self.home_points + self.away_points

    def over(self, line: float, *, shift: float = 0.0) -> float:
        """P(total over `line`), with any push set aside."""
        total = self.total + shift
        push = np.mean(total == line)
        return float(np.mean(total > line) / (1 - push)) if push < 1 else 0.5

    def cover(self, line: float, *, shift: float = 0.0) -> float:
        """P(home margin beats the home line), with any push set aside."""
        margin = self.margin + shift
        push = np.mean(margin == line)
        return float(np.mean(margin > line) / (1 - push)) if push < 1 else 0.5


def seed_for(game_id: str) -> int:
    """A fixed seed per game, so two builds simulate the same games identically."""
    return zlib.crc32(game_id.encode())


def simulate(tables: Tables, home_points: float, away_points: float, *, game_id: str,
             simulations: int = SIMULATIONS) -> GameSimulation:
    """Simulate one game whose teams the game model projects to score
    `home_points` and `away_points`."""
    rng = np.random.default_rng(seed_for(game_id))
    per_team = tables.mean_drives / 2
    defense = tables.defensive_points
    home_table = np.cumsum(tables.tilted(home_points / per_team - defense), axis=1)
    away_table = np.cumsum(tables.tilted(away_points / per_team - defense), axis=1)
    values = tables.values

    drives = rng.choice(tables.drives, size=simulations)
    home_first = rng.random(simulations) < 0.5
    score = np.zeros((simulations, 2))                      # home, away
    volume = np.zeros((2, 2))                               # [team][dropbacks, rushes]
    longest = int(drives.max())

    def play(k: np.ndarray, active: np.ndarray, phase: np.ndarray) -> None:
        home_has = (k % 2 == 0) == home_first
        offense = np.where(home_has, 0, 1)
        diff = np.where(home_has, score[:, 0] - score[:, 1], score[:, 1] - score[:, 0])
        state = state_index(phase, diff)
        u = rng.random(simulations)
        cdf = np.where(home_has[:, None], home_table[state], away_table[state])
        outcome = values[np.minimum((u[:, None] > cdf).sum(axis=1), len(values) - 1)]
        gained = np.where(active, outcome, 0.0)
        # Net points: a positive value to the offense, a defensive score (negative) to the defense.
        score[:, 0] += np.where(home_has, np.maximum(gained, 0), np.maximum(-gained, 0))
        score[:, 1] += np.where(home_has, np.maximum(-gained, 0), np.maximum(gained, 0))
        for team in (0, 1):
            mine = active & (offense == team)
            volume[team, 0] += tables.dropbacks[state[mine]].sum()
            volume[team, 1] += tables.rushes[state[mine]].sum()

    for k in range(longest):
        active = k < drives
        fraction = k / drives
        phase = np.where(fraction < 0.5, 0, np.where(fraction < 0.75, 1, 2))
        play(np.full(simulations, k), active, phase)

    for extra in range(MAX_OVERTIME_DRIVES):
        tied = score[:, 0] == score[:, 1]
        if not tied.any():
            break
        # Sudden death, continuing the alternation.
        play(drives + extra, tied, np.full(simulations, 2))
    still = score[:, 0] == score[:, 1]
    if still.any():
        home_share = home_points / max(home_points + away_points, 1e-9)
        home_wins = rng.random(simulations) < home_share
        score[still & home_wins, 0] += 3
        score[still & ~home_wins, 1] += 3

    return GameSimulation(home_points=score[:, 0], away_points=score[:, 1],
                          home_dropbacks=volume[0, 0] / simulations,
                          home_rushes=volume[0, 1] / simulations,
                          away_dropbacks=volume[1, 0] / simulations,
                          away_rushes=volume[1, 1] / simulations)
