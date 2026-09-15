"""Unit health: how much of a unit is actually going to play.

A list of injured names does not say whether a unit is in trouble. This does,
by weighting each player by the share of his unit's snaps he has been taking
and by how likely a player with his designation is to play:

    availability = sum(share x P(plays)) / sum(share)

`P(plays)` is measured, not assumed (`metrics.injury_base_rates`): Out is
zero, Doubtful is under one percent, Questionable is about two thirds and
depends on his last practice. A unit whose only injury is a backup barely
moves; a unit missing a player who takes 90% of its snaps drops hard.

Snap shares come from this season when there are games to read and last
season otherwise, so a Week 1 preview still has weights.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from browns_report.metrics import injury_base_rates as rates_mod
from browns_report.metrics.injuries import PlayerInjury, match_key
from browns_report.metrics.units_map import UNIT_LABELS, UNITS


@dataclass(frozen=True)
class PlayerAvailability:
    player: str
    unit: str
    share: float
    status: str | None
    practice_final: str | None
    probability: float
    sample: int
    basis: str

    @property
    def snaps_at_risk(self) -> float:
        return self.share * (1 - self.probability)


@dataclass
class UnitHealth:
    unit: str
    label: str
    availability: float | None
    share_at_risk: float
    players: list[PlayerAvailability] = field(default_factory=list)

    @property
    def missing(self) -> list[PlayerAvailability]:
        return [p for p in self.players if p.probability < 0.5]

    @property
    def doubtful(self) -> list[PlayerAvailability]:
        return [p for p in self.players if 0.5 <= p.probability < 0.95]


_match_key = match_key


def build(shares: pd.DataFrame, injuries: list[PlayerInjury],
          base_rates: pd.DataFrame | None) -> list[UnitHealth]:
    """Availability per unit, from snap shares and the injury read-out."""
    listed = {_match_key(row.player): row for row in injuries}
    health: list[UnitHealth] = []

    for unit in UNITS:
        rows = shares[shares["unit"] == unit] if not shares.empty else shares
        players: list[PlayerAvailability] = []
        weighted, total = 0.0, 0.0
        for row in getattr(rows, "itertuples", list)():
            share = float(row.share) if pd.notna(row.share) else 0.0
            if share <= 0:
                continue
            injury = listed.get(_match_key(row.player))
            rate = None
            if injury is not None:
                rate = rates_mod.probability(base_rates, injury.status, injury.practice_final)
            probability = 1.0 if rate is None else rate.probability
            if injury is not None and injury.status in ("Out", "Injured Reserve"):
                probability = 0.0
            total += share
            weighted += share * probability
            if injury is not None:
                players.append(PlayerAvailability(
                    player=row.player, unit=unit, share=share, status=injury.status,
                    practice_final=injury.practice_final, probability=probability,
                    sample=0 if rate is None else rate.sample,
                    basis="" if rate is None else rate.basis))
        availability = (weighted / total) if total > 0 else None
        at_risk = sum(p.snaps_at_risk for p in players)
        health.append(UnitHealth(unit=unit, label=UNIT_LABELS[unit],
                                 availability=availability, share_at_risk=at_risk,
                                 players=sorted(players, key=lambda p: -p.snaps_at_risk)))
    return health


def side_availability(health: list[UnitHealth], units: tuple[str, ...]) -> float | None:
    """Availability across several units, weighted by nothing but their own
    shares -- a plain mean of the units that have a figure."""
    values = [h.availability for h in health if h.unit in units and h.availability is not None]
    return sum(values) / len(values) if values else None
