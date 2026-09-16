"""Choosing the players who get a card.

About fifteen on offense, fifteen on defense, the kicker and the punter --
enough to explain a unit, not a 53-man roster. Three rules, in order:

1. **Usage first.** A player taking at least `USAGE_THRESHOLD` of his unit's
   snaps is eligible on that alone. Snaps are what happened.
2. **The depth chart fills the template.** Each position slot wants a set
   number of names (one quarterback, four receivers, five linemen); the
   club's own chart, in rank order, supplies whoever usage did not.
3. **Injuries adjust it.** A player ruled out or on injured reserve is
   dropped and the next man at his slot is promoted, marked `elevated` so the
   page can say why he is there.

Before a team's first game there are no current snaps, so the shares passed
in already blend last season (see `metrics.depth.blended_shares`) and the
chart does the rest.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from browns_report.metrics.injuries import PlayerInjury, match_key
from browns_report.metrics.units_map import UNIT_LABELS, slot_order

USAGE_THRESHOLD = 0.35

# unit -> how many cards that unit gets
OFFENSE_TEMPLATE = {"QB": 1, "RB": 2, "WR": 4, "TE": 2, "OL": 5}
DEFENSE_TEMPLATE = {"DL": 5, "LB": 3, "CB": 3, "S": 2}
SPECIALIST_SLOTS = ("pk", "p")


@dataclass(frozen=True)
class Card:
    unit: str
    label: str
    player: str
    share: float | None
    rank: int | None          # depth-chart rank, when listed
    status: str | None        # injury designation, when any
    elevated: bool            # promoted because someone ahead is out
    reason: str               # "usage" or "depth chart"
    gsis_id: str | None = None


def _out(injury: PlayerInjury | None) -> bool:
    return injury is not None and injury.status in ("Out", "Injured Reserve")


def _share_of(share_by_player: dict, player: str) -> float:
    """A listed player's snap share, or -1 when he has none, so that everyone
    who has played sorts ahead of everyone who has not."""
    share = share_by_player.get(player)
    return -1.0 if share is None or pd.isna(share) else float(share)


def select(shares: pd.DataFrame, listed: pd.DataFrame, injuries: list[PlayerInjury],
           *, usage_threshold: float = USAGE_THRESHOLD) -> list[Card]:
    """The card set for one team, offense then defense then specialists."""
    by_key = {match_key(row.player): row for row in injuries or []}
    share_by_player = ({} if shares is None or shares.empty
                       else shares.set_index("player")["share"].to_dict())
    gsis_by_player = {}
    if listed is not None and not listed.empty:
        gsis_by_player = listed.dropna(subset=["player"]).set_index("player")["gsis_id"].to_dict()

    cards: list[Card] = []
    for template in (OFFENSE_TEMPLATE, DEFENSE_TEMPLATE):
        for unit, wanted in template.items():
            cards.extend(_unit_cards(unit, wanted, shares, listed, by_key,
                                     share_by_player, gsis_by_player, usage_threshold))
    cards.extend(_specialists(listed, by_key, share_by_player, gsis_by_player))
    return cards


def _unit_cards(unit, wanted, shares, listed, injuries, share_by_player,
                gsis_by_player, usage_threshold) -> list[Card]:
    chosen: list[Card] = []
    seen: set[str] = set()

    unit_shares = (shares[shares["unit"] == unit].sort_values("share", ascending=False)
                   if shares is not None and not shares.empty else pd.DataFrame())
    for row in getattr(unit_shares, "itertuples", list)():
        if len(chosen) >= wanted:
            break
        injury = injuries.get(match_key(row.player))
        if _out(injury) or pd.isna(row.share) or row.share < usage_threshold:
            continue
        chosen.append(Card(unit=unit, label=UNIT_LABELS[unit], player=row.player,
                           share=float(row.share), rank=None,
                           status=None if injury is None else injury.status,
                           elevated=False, reason="usage",
                           gsis_id=gsis_by_player.get(row.player)))
        seen.add(match_key(row.player))

    unit_listed = (listed[listed["unit"] == unit]
                   if listed is not None and not listed.empty else pd.DataFrame())
    if not unit_listed.empty:
        # The chart fills what usage did not, ordered by who actually plays.
        # Chart order alone is wrong about a backfield: Cleveland lists a
        # blocking fullback at his own slot (6 snaps), a second running back
        # who has not played one, and a third who took 18 -- so both slot
        # order and rank order hand the card to a man who does not carry it.
        # Rank breaks ties only among players with no snaps at all.
        unit_listed = unit_listed.assign(
            _share=[_share_of(share_by_player, player) for player in unit_listed["player"]],
            _slot=[slot_order(slot) for slot in unit_listed["slot"]],
        ).sort_values(["_share", "rank", "_slot"], ascending=[False, True, True])
    for row in getattr(unit_listed, "itertuples", list)():
        if len(chosen) >= wanted:
            break
        key = match_key(row.player)
        if key in seen:
            continue
        injury = injuries.get(key)
        if _out(injury):
            continue
        ahead_out = any(
            _out(injuries.get(match_key(other.player)))
            for other in unit_listed.itertuples()
            if other.slot == row.slot and other.rank < row.rank)
        chosen.append(Card(unit=unit, label=UNIT_LABELS[unit], player=row.player,
                           share=share_by_player.get(row.player),
                           rank=int(row.rank) if pd.notna(row.rank) else None,
                           status=None if injury is None else injury.status,
                           elevated=bool(ahead_out) or (row.rank or 1) > 1,
                           reason="depth chart",
                           gsis_id=getattr(row, "gsis_id", None)))
        seen.add(key)
    return chosen


def _specialists(listed, injuries, share_by_player, gsis_by_player) -> list[Card]:
    if listed is None or listed.empty:
        return []
    # Slot codes arrive upper case from the depth chart ("PK", "P", "LS") and
    # lower case elsewhere. Matching one spelling silently produced a card set
    # with no kicker and no punter.
    slots = listed["slot"].fillna("").str.lower()
    cards = []
    for slot in SPECIALIST_SLOTS:
        rows = listed[slots == slot].sort_values("rank")
        for row in rows.itertuples():
            injury = injuries.get(match_key(row.player))
            if _out(injury):
                continue
            cards.append(Card(unit="ST", label=UNIT_LABELS["ST"], player=row.player,
                              share=share_by_player.get(row.player),
                              rank=int(row.rank) if pd.notna(row.rank) else None,
                              status=None if injury is None else injury.status,
                              elevated=False, reason="depth chart",
                              gsis_id=getattr(row, "gsis_id", None)))
            break
    return cards


def counts(cards: list[Card]) -> dict[str, int]:
    out: dict[str, int] = {}
    for card in cards:
        out[card.unit] = out.get(card.unit, 0) + 1
    return out
