"""The vocabulary the written notes speak in.

Thirty players and a dozen units all described as "above average" is
technically correct and reads like a form letter. This module holds every
phrasing and every sentence shape a note can reach for, so the same finding
can be said many ways and a page reads like prose.

Variety comes from three places, which multiply:

* **Bands** -- what the claim is, and the several ways to word it.
* **Templates** -- the shape of the sentence itself, so two notes in the same
  band do not merely swap an adjective inside an identical frame.
* **The ledger** -- what the page has already used, so a document exhausts its
  vocabulary before it repeats any of it.

Four rules keep variety from becoming imprecision. The first three are carried
over from guards-report, which shipped the bug the third one prevents.

**Variety is in the wording, never in the claim.** Every phrasing inside one
band means the same thing. If two phrasings would leave a reader with
different beliefs, they belong to different bands.

**A subject reads the same way every time.** The choice starts from a stable
hash of the subject and the aspect -- not a random draw, not a rotation -- so a
report is identical between builds. Python's builtin `hash` is unusable here:
string hashing is salted per process, so the same report would word itself
differently on every run.

**Neighbours differ.** A stable hash alone still hands the same adjective to
two units in a row often enough to notice.

**A team is not a unit.** A club described in unit vocabulary produces "CLE is
one of the better units in points per game", so the two scales are kept apart.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class Scale:
    """A ladder of claims, each with the several ways it can be said.

    `mode` says how a value meets a band: ranks count up from the best, so they
    match at or below a limit; percentiles and margins match at or above.
    """

    key: str
    mode: str                       # "at_most" or "at_least"
    bands: tuple[tuple[float, str, tuple[str, ...]], ...]

    def band(self, value) -> tuple[str, tuple[str, ...]] | None:
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if number != number:            # NaN
            return None
        for limit, name, phrasings in self.bands:
            if (number <= limit) if self.mode == "at_most" else (number >= limit):
                return name, phrasings
        return None


# --------------------------------------------------------------------------
# Scales
# --------------------------------------------------------------------------

# Keyed by how sure a projection is, whichever side it likes: 0.5 to 1.
CONFIDENCE = Scale("confidence", "at_least", (
    (0.80, "commanding", (
        "a heavy favorite", "strongly favored", "the clear side",
        "favored by a distance",
    )),
    (0.65, "clear", (
        "a clear favorite", "favored by some way", "the better side here",
        "comfortably the likelier winner",
    )),
    (0.55, "slight", (
        "a slight favorite", "narrowly favored", "the marginally likelier side",
        "a shade the better side",
    )),
    (0.0, "coinflip", (
        "close to a coin flip", "a genuine toss-up", "as even as games get",
        "too close to call",
    )),
))

# Keyed by how far a projection sits from the closing line, in points. This is
# the number that says whether a model is telling a reader anything the market
# has not already priced.
MARKET_GAP = Scale("market_gap", "at_least", (
    (3.0, "wide", (
        "a real disagreement with the market", "a long way from the market line",
        "well clear of the market",
    )),
    (1.5, "some", (
        "a little clear of the market", "modestly off the market line",
        "a mild disagreement",
    )),
    (0.0, "aligned", (
        "in line with the market", "close to the market line",
        "saying what the market says", "no argument with the line",
    )),
))


SCALES = {s.key: s for s in (CONFIDENCE, MARKET_GAP)}


# --------------------------------------------------------------------------
# Sentence shapes
# --------------------------------------------------------------------------
# Each template is a format string over named fields. Every template in a bank
# must be grammatical with every phrasing in the scale it pairs with, because
# the picker treats them as interchangeable. A test renders the whole cross
# product and checks it.

PROJECTION_TEMPLATES = (
    "{favorite} by {margin} over {underdog}, {confidence} to win: {phrase}",
    "the model makes {favorite} {margin} points better than {underdog}, with a "
    "{confidence} chance to win: {phrase}",
    "{phrase_cap}: {favorite} by {margin} over {underdog}, {confidence} to win",
)

# A report is built before kickoff, so the line it reads is the market's
# current one, not the close: "the market closed TB by 8.5" was false on every
# build. The held-out record is still measured against real closing lines.
MARKET_TEMPLATES = (
    "against a market line of {market}, the model makes it {model}, {phrase}",
    "the market has {market} and the model says {model}: {phrase}",
    "{phrase_cap}: {model} against a market line of {market}",
)

# Added when the model and the market favor different clubs, which the
# spread figures alone leave the reader to notice.
MARKET_SIDES_TEMPLATES = (
    "the two do not even agree on the favorite",
    "that puts the model and the market on opposite sides",
    "the model and the market pick different favorites",
)

# None of these opens on the figure: a sentence beginning with a numeral
# ("3.1 points of it is pass protection") reads as a table cell, not prose.
# Sits straight after a projection that differs from the close. The record
# is stated flat, because the finding behind it is that a large disagreement is
# where the model is most wrong, not a signal -- and the prose must never let a
# gap read as an edge.
DISAGREEMENT_TEMPLATES = (
    "when the model and the market have been {band} apart, the result has landed "
    "on the model's side of the line {rate} of the time across {games}: {verdict}",
    "across {games} held out with a gap of {band}, the result came in on the "
    "model's side of the line {rate} of the time: {verdict}",
    "gaps of {band} have gone the model's way {rate} of the time over {games}: "
    "{verdict}",
)

# Player projections. A median alone reads as a promise, so every one of these
# carries its range; none uses a pronoun for the player.
PASSER_TEMPLATES = (
    "{player} projects to {median} passing yards at the median, {low} to {high} in "
    "80% of games",
    "the passing median for {player} is {median} yards, with 80% of games between "
    "{low} and {high}",
    "{possessive} passing yards center on {median}, from {low} to {high} in 80% of games",
)

SCORER_TEMPLATES = (
    "{player} is {club_possessive} likeliest scorer at {chance}, with {median} {stat} at "
    "the median ({low} to {high})",
    "the likeliest {club} touchdown is {player}: {chance} to score, and {median} {stat} "
    "at the median",
    "at {chance} to score, {player} leads {club_possessive} touchdown chances; the "
    "{stat_compound} median is {median}, {low} to {high} in 80% of games",
)

DRIVER_TEMPLATES = (
    "{label} is worth {points} of that to {team}",
    "{label} swings {points} of it in {possessive} favor",
    "{label} accounts for {points} of the gap, to {team}",
)

TEMPLATES = {
    "projection": PROJECTION_TEMPLATES,
    "market": MARKET_TEMPLATES,
    "market_sides": MARKET_SIDES_TEMPLATES,
    "disagreement": DISAGREEMENT_TEMPLATES,
    "driver": DRIVER_TEMPLATES,
    "passer": PASSER_TEMPLATES,
    "scorer": SCORER_TEMPLATES,
}

def _start(subject: str, aspect: str, size: int) -> int:
    """Where this subject starts in a list of options.

    zlib.crc32, not `hash`: Python salts string hashing per process, so the
    same report would word itself differently on every run.
    """
    return zlib.crc32(f"{subject}|{aspect}".encode("utf-8")) % max(1, size)


class Ledger:
    """What the page has already said.

    The picker starts from the stable hash of the subject, then takes the
    least-used option from there. A document therefore works through its whole
    vocabulary before reusing any of it, and still renders identically twice,
    because ties break on that fixed starting order rather than on chance.
    """

    def __init__(self) -> None:
        self._used: dict[str, int] = {}
        self._said: set[str] = set()

    def pick(self, options: Sequence[str], *, subject: str, aspect: str,
             avoid: Iterable[str] = ()) -> str:
        if not options:
            return ""
        banned = set(avoid)
        start = _start(subject, aspect, len(options))
        order = [options[(start + step) % len(options)] for step in range(len(options))]
        allowed = [o for o in order if o not in banned] or order
        best = min(range(len(allowed)),
                   key=lambda i: (self._used.get(allowed[i], 0), i))
        word = allowed[best]
        self._used[word] = self._used.get(word, 0) + 1
        return word

    def describe(self, scale: Scale | str, value, *, subject: str, aspect: str,
                 avoid: Iterable[str] = ()) -> str | None:
        """The wording for a value on a scale, or None if it is off the scale."""
        resolved = SCALES[scale] if isinstance(scale, str) else scale
        band = resolved.band(value)
        if band is None:
            return None
        return self.pick(band[1], subject=subject,
                         aspect=f"{resolved.key}|{aspect}", avoid=avoid)

    def band_of(self, scale: Scale | str, value) -> str | None:
        resolved = SCALES[scale] if isinstance(scale, str) else scale
        band = resolved.band(value)
        return None if band is None else band[0]

    def template(self, bank: str, *, subject: str, aspect: str = "") -> str:
        return self.pick(TEMPLATES[bank], subject=subject,
                         aspect=f"template|{bank}|{aspect}")

    def remember(self, sentence: str) -> bool:
        """Record a finished sentence; False if the page has already said it.

        A vocabulary is finite, so on a long page the phrasings cycle and two
        findings can land on the same band, the same wording and the same
        frame. The renderer uses this to step to another frame rather than
        print the sentence twice.
        """
        if sentence in self._said:
            return False
        self._said.add(sentence)
        return True

    @property
    def counts(self) -> dict[str, int]:
        return dict(self._used)
