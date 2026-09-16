"""What a projection model hands the insight engine.

Stage 7 fits the models; nothing in `insight` knows how. This module is the
seam between them, and it exists now, before any model does, for three
reasons.

**The prose can be built and tested first.** Every sentence about a projection
is written and pinned against a hand-built `ProjectedGame`, so Stage 7 has
only to fill the contract rather than also invent how a projection reads.

**The honesty rule is in the type.** The roadmap's bar is that every model is
measured against the closing line, so `market_margin` and `Backtest` are
fields, not extras. A projection that cannot say how it has done is a
projection the note will decline to talk up.

**A margin needs a sign convention, once.** Everything here is stated as the
*home* team's margin: positive favors the home side. Converting at every call
site is how a report ends up confidently backing the wrong team.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class Driver:
    """One named contribution to the projected margin.

    `points` carries the same sign convention as the margin: positive favors
    the home team. A driver is what makes a projection explainable -- "three
    of these points are the quarterback" is worth more to a reader than the
    margin alone.
    """

    label: str
    points: float
    detail: str = ""


@dataclass(frozen=True)
class Backtest:
    """How the model has actually done, held out.

    `market_margin_error` is the same error for the closing line over the same
    games. A model that cannot beat the close is not useless, but a note must
    not imply otherwise, so the comparison travels with the projection.
    """

    seasons: tuple[int, int]
    games: int
    margin_error: float                      # mean absolute error, in points
    market_margin_error: float | None = None
    log_loss: float | None = None
    baseline_log_loss: float | None = None

    @property
    def beats_market(self) -> bool | None:
        if self.market_margin_error is None:
            return None
        return self.margin_error < self.market_margin_error

    @property
    def beats_baseline(self) -> bool | None:
        if self.log_loss is None or self.baseline_log_loss is None:
            return None
        return self.log_loss < self.baseline_log_loss


@dataclass(frozen=True)
class Disagreement:
    """How held-out disagreements with the market of about this size resolved.

    Measured on 2012-2025, the result landed on the model's side of the closing
    line about half the time in *every* size of disagreement -- 49.1% when the
    two were 4.5 to 6 points apart -- and the model's error was far worse than
    the line's exactly when they disagreed most. A large gap is where the model
    is most wrong, not a signal. A projection that differs from the close has
    to carry this record, or a reader will read the gap as an edge.
    """

    low: float
    high: float | None           # None: open-ended
    games: int
    model_side_rate: float       # non-push results on the model's side of the line
    model_error: float
    market_error: float

    # Winning at standard -110 prices needs 110/210 of results.
    BREAK_EVEN = 110 / 210


@dataclass(frozen=True)
class ProjectedGame:
    """One game's projection, in the units a note can print.

    Every margin is the **home** team's: positive favors the home side, which
    is the convention `nflverse` schedules use for a spread as well.
    """

    home: str
    away: str
    margin: float                            # projected home margin
    win_probability: float                   # for the home team, 0 to 1
    total: float | None = None
    margin_interval: tuple[float, float] | None = None
    market_margin: float | None = None       # market spread at the build, as a home margin
    market_total: float | None = None
    # Margin -> probability of landing exactly there. The NFL's key numbers
    # (3, 7, 10) are why the margin distribution is empirical and not normal.
    key_numbers: Mapping[int, float] = field(default_factory=dict)
    drivers: tuple[Driver, ...] = ()
    backtest: Backtest | None = None
    disagreement: Disagreement | None = None

    @property
    def favorite(self) -> str:
        return self.home if self.margin >= 0 else self.away

    @property
    def underdog(self) -> str:
        return self.away if self.margin >= 0 else self.home

    @property
    def spread(self) -> float:
        """The projected margin as a positive number of points."""
        return abs(self.margin)

    def margin_for(self, team: str) -> float:
        """The projected margin from one club's point of view."""
        if team == self.home:
            return self.margin
        if team == self.away:
            return -self.margin
        raise KeyError(f"{team} is not playing in {self.away} at {self.home}")

    @property
    def confidence(self) -> float:
        """How sure the model is, whichever side it likes: 0.5 to 1."""
        return max(self.win_probability, 1 - self.win_probability)

    @property
    def market_gap(self) -> float | None:
        """Model margin minus the market's, in points.

        Positive means the model likes the home team more than the market does.
        This is the number that says whether a projection is telling the reader
        anything the market has not already priced.
        """
        if self.market_margin is None:
            return None
        return self.margin - self.market_margin

    @property
    def leading_drivers(self) -> tuple[Driver, ...]:
        """Drivers worth naming, largest contribution first."""
        return tuple(sorted(self.drivers, key=lambda d: (-abs(d.points), d.label)))

    @property
    def key_number_odds(self) -> tuple[tuple[int, float], ...]:
        """The likeliest exact margins, likeliest first.

        Ties break on the margin itself so the order never depends on dict
        insertion.
        """
        return tuple(sorted(self.key_numbers.items(),
                            key=lambda item: (-item[1], item[0])))
