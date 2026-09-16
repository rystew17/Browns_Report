"""The vocabulary the written notes speak in.

Thirty players and a dozen units all described as "above average" is
technically correct and reads like a form letter. This module holds every
phrasing a note can reach for, so the same finding can be said several ways
and a page reads like prose rather than a template.

Three rules keep variety from becoming imprecision, carried over from
guards-report, which shipped the bug the third one prevents.

**Variety is in the wording, never in the claim.** Every phrasing inside one
band means the same thing. If two phrasings would leave a reader with
different beliefs, they belong to different bands.

**A subject reads the same way every time.** The choice is a stable hash of
the subject and the thing being described -- not a random draw, not a
rotation -- so one team's page is consistent with itself and identical
between builds. Python's builtin `hash` is unusable here: string hashing is
salted per process, so the same report would word itself differently on every
run.

**Neighbours differ.** A stable hash alone still hands the same adjective to
two units in a row often enough to notice, so the caller passes what it has
already used and the picker steps to its next choice.
"""

from __future__ import annotations

import zlib
from typing import Iterable, Sequence

# --------------------------------------------------------------------------
# Bands
# --------------------------------------------------------------------------
# Keyed by rank among the 32 clubs. The band is the claim; the list is only
# how it can be said. Each entry completes "the unit is ...".

RANK_BANDS: tuple[tuple[int, str, tuple[str, ...]], ...] = (
    (3, "elite", (
        "one of the best in the league", "elite", "among the very best",
        "a genuine strength", "as good as any",
    )),
    (8, "strong", (
        "clearly above average", "strong", "one of the better units",
        "comfortably better than most", "a plus unit",
    )),
    (13, "above", (
        "a shade above average", "modestly above average", "slightly better than most",
        "on the right side of average", "a little better than the middle",
    )),
    (20, "middling", (
        "middle of the pack", "average", "unremarkable", "close to the league norm",
        "neither a strength nor a weakness",
    )),
    (25, "below", (
        "below average", "a little worse than most", "on the wrong side of average",
        "short of the league norm", "a modest weakness",
    )),
    (29, "poor", (
        "poor", "clearly below average", "one of the weaker units",
        "a real weakness", "well short of the league",
    )),
    (33, "worst", (
        "among the worst in the league", "close to the bottom", "a glaring weakness",
        "one of the league's worst", "the bottom of the league",
    )),
)

# Keyed by what a matchup gap is worth, in points per game.
EDGE_BANDS: tuple[tuple[float, str, tuple[str, ...]], ...] = (
    (6.0, "decisive", (
        "a mismatch", "the sort of gap that decides games", "a decisive edge",
        "a lopsided meeting",
    )),
    (3.0, "clear", (
        "a clear edge", "a meaningful advantage", "the better of it by some way",
        "a solid advantage",
    )),
    (1.0, "slight", (
        "a slight edge", "a modest advantage", "the better of it",
        "a small but real advantage",
    )),
    (0.0, "marginal", (
        "barely an edge at all", "a marginal advantage", "the thinnest of edges",
    )),
)

# Keyed by percentile among qualified players at the position.
PLAYER_BANDS: tuple[tuple[float, str, tuple[str, ...]], ...] = (
    (90.0, "elite", (
        "among the best at the position", "elite by this measure",
        "in the league's top tier", "as good as the position gets",
    )),
    (75.0, "strong", (
        "well above the position's average", "strong by this measure",
        "clearly better than most at the position", "a plus performer here",
    )),
    (25.0, "middling", (
        "about average for the position", "unremarkable by this measure",
        "in the middle of the position",
    )),
    (10.0, "weak", (
        "below the position's average", "worse than most at the position",
        "a weak point by this measure",
    )),
    (0.0, "worst", (
        "among the worst at the position", "close to the bottom of the position",
        "a glaring weakness by this measure",
    )),
)


def band_for_rank(rank: int | None) -> tuple[str, tuple[str, ...]] | None:
    if rank is None:
        return None
    for limit, name, phrasings in RANK_BANDS:
        if rank <= limit:
            return name, phrasings
    return None


def band_for_worth(worth: float | None) -> tuple[str, tuple[str, ...]] | None:
    if worth is None:
        return None
    size = abs(worth)
    for limit, name, phrasings in EDGE_BANDS:
        if size >= limit:
            return name, phrasings
    return None


def band_for_percentile(percentile: float | None) -> tuple[str, tuple[str, ...]] | None:
    if percentile is None:
        return None
    for limit, name, phrasings in PLAYER_BANDS:
        if percentile >= limit:
            return name, phrasings
    return None


def pick(options: Sequence[str], *, subject: str, aspect: str,
         avoid: Iterable[str] = ()) -> str:
    """One phrasing, chosen the same way forever for the same subject.

    `avoid` holds what the caller has already used nearby; the picker steps
    to its next choice rather than repeating, and gives up stepping once it
    has been round the list.
    """
    if not options:
        return ""
    used = set(avoid)
    start = zlib.crc32(f"{subject}|{aspect}".encode("utf-8")) % len(options)
    for step in range(len(options)):
        candidate = options[(start + step) % len(options)]
        if candidate not in used:
            return candidate
    return options[start]


def describe_rank(rank: int | None, *, subject: str, aspect: str,
                  avoid: Iterable[str] = ()) -> str | None:
    band = band_for_rank(rank)
    return None if band is None else pick(band[1], subject=subject, aspect=aspect, avoid=avoid)


def describe_edge(worth: float | None, *, subject: str, aspect: str,
                  avoid: Iterable[str] = ()) -> str | None:
    band = band_for_worth(worth)
    return None if band is None else pick(band[1], subject=subject, aspect=aspect, avoid=avoid)


def describe_player(percentile: float | None, *, subject: str, aspect: str,
                    avoid: Iterable[str] = ()) -> str | None:
    band = band_for_percentile(percentile)
    return None if band is None else pick(band[1], subject=subject, aspect=aspect, avoid=avoid)
