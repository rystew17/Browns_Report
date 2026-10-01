"""The held-out record of every price this report publishes.

A page that posts a number should say how that number has done on games it
never saw. Spread covers and totals are priced by the possession simulation
and scored here once, in a pre-registered test, rather than on every build:
scoring them means simulating 2,700 games. The moneyline is scored by every
build, from the backtest the projection already runs, so it is read live.

Log loss, lower better. A coin flip scores 0.693. Every figure below is
against the closing line, which is the hardest price there is: all of them
sit on the wrong side of a coin flip, which is the honest summary of what
this page is and is not.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

COIN = math.log(2)


@dataclass(frozen=True)
class PriceRecord:
    label: str
    seasons: tuple[int, int]
    games: int
    log_loss: float | None
    reading: str
    measured: str          # when, and by what


# Measured by scripts/experiments/possession_simulation.py (adopted 2026-09-21)
# and re-checked by simulation_shape.py (2026-09-30), both pre-registered.
SIMULATED = (
    PriceRecord(
        label="Spread: home covers", seasons=(2016, 2025), games=2696, log_loss=0.7030,
        reading="worse than a coin flip: the model's disagreements with the closing "
                "line are mostly noise",
        measured="pre-registered test, 2026-09-21"),
    PriceRecord(
        label="Total: over", seasons=(2016, 2025), games=2738, log_loss=0.6969,
        reading="worse than a coin flip, and better than the curve it replaced (0.6993)",
        measured="pre-registered test, 2026-09-21"),
)


def moneyline(backtest) -> PriceRecord | None:
    """The moneyline's record, as this build's own backtest measured it."""
    if backtest is None or backtest.win_log_loss is None:
        return None
    market = backtest.market_win_log_loss
    reading = ("better than a coin flip, and still behind the market's own prices"
               if market is not None and backtest.win_log_loss < COIN < market + 1
               else "scored against the market's own prices")
    if market is not None:
        reading = (f"better than a coin flip, behind the market's {market:.3f}"
                   if backtest.win_log_loss < COIN
                   else f"worse than a coin flip, and behind the market's {market:.3f}")
    return PriceRecord(label="Moneyline: home wins",
                       seasons=(backtest.first_season, backtest.last_season),
                       games=backtest.games, log_loss=backtest.win_log_loss,
                       reading=reading, measured="this build's own backtest")


def published(backtest) -> list[PriceRecord]:
    """Every market on the betting page that has a held-out record."""
    records = list(SIMULATED)
    live = moneyline(backtest)
    if live is not None:
        records.append(live)
    return records
