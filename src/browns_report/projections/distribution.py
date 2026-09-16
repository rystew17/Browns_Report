"""The probability of every final margin, with the NFL's key numbers in it.

NFL margins are not normal. A game ends decided by exactly 3 points 15.1% of
the time; a normal with the right spread says 5.3%. Seven is 9.0% against 4.8%.
Any cover or push probability near a key number built on a normal is badly
wrong, so the distribution is:

    P(margin = k | projected mu)  proportional to  smooth(k; mu, sd) * weight(|k|)

-- a smooth density centred on the projection, reweighted per integer margin by
how much more (or less) often football lands there. The weights are fitted, not
assumed (`fit_weights`): 3 carries about 2.7 times its smooth share, 7 about
1.9, 14 about 1.6, and a tie about 0.14.

Two findings shaped this:

* **The spread of outcomes is constant.** Residual standard deviation is about
  13 points whatever the line (12.3-13.0 across buckets) and whatever the total
  (12.3-13.0), so one `sd` serves every game.
* **Key-number mass sits on the result, not the line.** Favorites of about ten
  still win by exactly 3 twelve percent of the time, so the weights attach to
  margins, never to the distance from the projection.

The 2015 move of the extra point to the 15 changed the shape -- six-point
margins went from 5.3% to 6.9% -- so weights are fitted on 2015 onward.

Held out on 2022-2025 the weights reproduced exact-margin frequencies (3 at
14.6% predicted against 15.4% observed) and moved the predicted push rate on
lines of exactly 3 or 7 from 3.0% to 7.4%, against 10.1% observed. They barely
change a win probability, which is expected: they move mass around the
favorite's margin, not across zero.

Totals cluster far more weakly -- the commonest totals are 3.5-3.9% each and
the largest over-representations sit in sparse tails -- so totals use a plain
normal and this machinery is for margins only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import erf, sqrt

import numpy as np

MAX_MARGIN = 80
MARGINS = np.arange(-MAX_MARGIN, MAX_MARGIN + 1)


def _smooth(mu: np.ndarray, sd: float) -> np.ndarray:
    z = (MARGINS[None, :] - np.asarray(mu, dtype=float)[:, None]) / sd
    density = np.exp(-0.5 * z * z)
    return density / density.sum(axis=1, keepdims=True)


@dataclass
class MarginDistribution:
    sd: float
    # weight[|k|] for k in 0..MAX_MARGIN; all ones is a discretised normal.
    weights: np.ndarray = field(default_factory=lambda: np.ones(MAX_MARGIN + 1))

    def pmf(self, mu) -> np.ndarray:
        """One row per projection: the probability of each margin in MARGINS."""
        grid = _smooth(np.atleast_1d(mu), self.sd) * self.weights[np.abs(MARGINS)][None, :]
        return grid / grid.sum(axis=1, keepdims=True)

    def win_probability(self, mu) -> np.ndarray:
        """Home win probability, a tie counted as half."""
        p = self.pmf(mu)
        return p[:, MARGINS > 0].sum(axis=1) + 0.5 * p[:, MARGINS == 0].sum(axis=1)

    def cover(self, mu, line) -> tuple[np.ndarray, np.ndarray]:
        """(home covers, push) against a home line, e.g. -3 when home is favored.

        `line` is stated the way nflverse states a spread: the home margin the
        market expects, positive when home is favored. Home covers when the
        result beats it. A push is only possible on a whole number.
        """
        p = self.pmf(mu)
        line = np.broadcast_to(np.asarray(line, dtype=float), (p.shape[0],))
        over = MARGINS[None, :] > line[:, None]
        push = MARGINS[None, :] == line[:, None]
        return (p * over).sum(axis=1), (p * push).sum(axis=1)

    def exact(self, mu, margin: int) -> np.ndarray:
        """Probability the home margin lands on exactly `margin`."""
        return self.pmf(mu)[:, MARGINS == margin].sum(axis=1)

    def key_numbers(self, mu, numbers=(3, 7, 10, 14)) -> dict[int, float]:
        """For one projection: the chance the favorite wins by exactly each number."""
        p = self.pmf(mu)[0]
        sign = 1 if float(np.atleast_1d(mu)[0]) >= 0 else -1
        return {n: float(p[MARGINS == sign * n].sum()) for n in numbers}


def fit_weights(mu: np.ndarray, results: np.ndarray, sd: float, *,
                iterations: int = 30) -> np.ndarray:
    """Per-margin weights that make the distribution reproduce observed margins.

    Starting from all ones, each weight is scaled by observed over expected
    count of games at that absolute margin, until they settle. The half-count
    added to both keeps a margin nobody has seen from being driven to zero.
    """
    smooth = _smooth(mu, sd)
    absolute = np.abs(MARGINS)
    clipped = np.clip(np.abs(np.asarray(results, dtype=float)).round().astype(int), 0, MAX_MARGIN)
    observed = np.bincount(clipped, minlength=MAX_MARGIN + 1)[:MAX_MARGIN + 1].astype(float)
    weights = np.ones(MAX_MARGIN + 1)
    for _ in range(iterations):
        grid = smooth * weights[absolute][None, :]
        grid /= grid.sum(axis=1, keepdims=True)
        expected = np.zeros(MAX_MARGIN + 1)
        np.add.at(expected, absolute, grid.sum(axis=0))
        weights *= (observed + 0.5) / (expected + 0.5)
    return weights


@dataclass
class TotalDistribution:
    """A plain normal for totals; see the module docstring for why."""

    sd: float

    def over(self, mu, line) -> np.ndarray:
        mu = np.atleast_1d(np.asarray(mu, dtype=float))
        line = np.broadcast_to(np.asarray(line, dtype=float), mu.shape)
        # Totals are whole numbers, so "over 44.5" and "over 44" both mean 45 or
        # more, and the continuous normal is read at 44.5 for each. `line + 0.5`
        # would be right for 44 and wrong for 44.5, the line nearly always used.
        threshold = np.floor(line) + 0.5
        z = (threshold - mu) / (self.sd * sqrt(2))
        return np.array([0.5 * (1 - erf(v)) for v in z])
