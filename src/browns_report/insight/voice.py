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

# Keyed by rank among the 32 clubs.
#
# Two scales, because the phrasings split into two grammatical kinds and
# mixing them produced "CLE is a real weakness in first downs per game". These
# complete "{club} is ..." and so are adjectival throughout: nothing here is a
# noun phrase naming the metric.
TEAM_RANK = Scale("team_rank", "at_most", (
    (3, "elite", (
        "elite", "among the very best", "one of the league's best",
        "as good as any", "near the top of the league",
        "in the league's top tier", "about as good as it gets",
    )),
    (8, "strong", (
        "clearly above average", "strong", "comfortably better than most",
        "solidly above the league", "better than most",
        "on the strong side of the league", "well clear of average",
    )),
    (13, "above", (
        "a shade above average", "modestly above average",
        "slightly better than most", "on the right side of average",
        "a little better than the middle", "marginally above the league",
        "a touch better than most",
    )),
    (20, "middling", (
        "middle of the pack", "average", "unremarkable", "close to the league norm",
        "squarely average", "in the middle of the league", "ordinary",
    )),
    (25, "below", (
        "below average", "a little worse than most", "on the wrong side of average",
        "short of the league norm", "slightly below the league",
        "a touch worse than most", "a shade below the norm",
        "modestly below average", "on the weaker side of the middle",
    )),
    (29, "poor", (
        "poor", "clearly below average", "well short of the league",
        "badly below the norm", "some way below average", "distinctly poor",
        "a long way below the middle", "struggling here", "well adrift",
    )),
    (33, "worst", (
        "among the worst in the league", "close to the bottom",
        "one of the league's worst", "at the bottom of the league",
        "as bad as it gets", "near the foot of the league",
        "about as poor as it gets", "down among the very worst",
        "rock bottom", "as weak as anyone",
    )),
))

# The same ladder as noun phrases naming the metric, for frames where the
# metric is the subject: "first downs per game is a real weakness for CLE".
TEAM_VERDICT = Scale("team_verdict", "at_most", (
    (3, "elite", (
        "a genuine strength", "a real strength", "a clear plus",
        "a standout",
    )),
    (8, "strong", ("a plus", "a strength", "a clear advantage", "a solid plus")),
    (13, "above", ("a mild plus", "a small advantage", "a slight edge")),
    (20, "middling", (
        "neither a strength nor a weakness", "a non-factor",
        "neither an asset nor a drag",
    )),
    (25, "below", (
        "a modest weakness", "a small drag", "a minor problem",
        "a mild soft spot", "a slight drag",
    )),
    (29, "poor", (
        "a real weakness", "a problem", "a genuine drag", "a sore spot",
        "a persistent hole", "a serious shortcoming",
    )),
    (33, "worst", (
        "a glaring weakness", "a severe weakness", "a crippling weakness",
        "an outright liability", "the sorest spot on the roster",
        "a gaping hole", "a chronic failing",
    )),
))

# The same ladder, worded about a unit rather than a club.
UNIT_RANK = Scale("unit_rank", "at_most", (
    (3, "elite", (
        "one of the best units in the league", "elite", "among the very best",
        "a genuine strength", "as good as any unit in the league",
        "in the league's top tier", "a real strength",
    )),
    (8, "strong", (
        "clearly above average", "strong", "one of the better units",
        "comfortably better than most", "a plus unit", "well clear of average",
    )),
    (13, "above", (
        "a shade above average", "modestly above average",
        "slightly better than most units", "on the right side of average",
        "a little better than the middle",
    )),
    (20, "middling", (
        "middle of the pack", "average", "unremarkable", "close to the league norm",
        "neither a strength nor a weakness", "squarely average",
    )),
    (25, "below", (
        "below average", "a little worse than most units",
        "on the wrong side of average", "short of the league norm",
        "a modest weakness",
    )),
    (29, "poor", (
        "poor", "clearly below average", "one of the weaker units",
        "a real weakness", "well short of the league",
    )),
    (33, "worst", (
        "among the worst in the league", "close to the bottom", "a glaring weakness",
        "one of the league's worst units", "the bottom of the league",
    )),
))

# Keyed by what a matchup gap is worth, in points per game or percentage
# points. Completes "-- {phrase} for the CLE defense".
EDGE = Scale("edge", "at_least", (
    (6.0, "decisive", (
        "a mismatch", "the sort of gap that decides games", "a decisive edge",
        "a lopsided meeting", "the clearest edge on the board", "a gulf",
        "an outright mismatch",
    )),
    (3.0, "clear", (
        "a clear edge", "a meaningful advantage", "the better of it by some way",
        "a solid advantage", "a real edge", "comfortably the better of it",
    )),
    (1.0, "slight", (
        "a slight edge", "a modest advantage", "the better of it",
        "a small but real advantage", "a narrow edge",
        "the thin end of an advantage",
    )),
    (0.0, "marginal", (
        "barely an edge at all", "a marginal advantage", "the thinnest of edges",
        "an edge in name only", "next to nothing",
    )),
))

# Keyed by percentile among qualified players at the position.
PLAYER = Scale("player", "at_least", (
    (90.0, "elite", (
        "among the best at the position", "elite", "in the position's top tier",
        "as good as the position gets", "near the top of the position",
        "one of the league's best at this",
    )),
    (75.0, "strong", (
        "well above the position's average", "strong",
        "clearly better than most at the position", "a plus performer",
        "comfortably above the position", "better than most at the position",
    )),
    (25.0, "middling", (
        "about average for the position", "unremarkable",
        "in the middle of the position", "ordinary for the position",
        "neither a strength nor a weakness",
    )),
    (10.0, "weak", (
        "below the position's average", "worse than most at the position",
        "a weak point", "short of the position's middle",
        "on the wrong side of the position",
    )),
    (0.0, "worst", (
        "among the worst at the position", "close to the bottom of the position",
        "a glaring weakness", "at the foot of the position",
        "as poor as the position gets",
    )),
))

# Keyed by a unit's availability, 0 to 1. Completes "the unit is ...".
AVAILABILITY = Scale("availability", "at_least", (
    (0.995, "whole", ("at full strength", "intact", "whole", "untouched")),
    (0.95, "near", (
        "close to full strength", "all but intact", "barely touched",
        "near enough whole",
    )),
    # These sit in frames that already count the snaps, so none of them says
    # "snaps" -- "missing real snaps: 89.6% of its usual snaps" was on the page.
    (0.85, "dented", (
        "dented", "short a contributor", "down a piece of the rotation",
        "missing a real piece",
    )),
    (0.70, "thin", (
        "thin", "short-handed", "noticeably light", "running light",
    )),
    (0.0, "gutted", (
        "badly short-handed", "gutted", "stripped to the reserves",
        "down to its backups",
    )),
))

# Keyed by a phase's special-teams EPA over league average, per game.
SPECIAL_TEAMS = Scale("special_teams", "at_least", (
    (1.5, "weapon", (
        "a weapon", "a genuine edge", "worth real field position",
        "one of the league's better phases",
    )),
    (0.5, "asset", (
        "an asset", "quietly positive", "on the right side of the ledger",
        "a small but real plus",
    )),
    (-0.5, "neutral", (
        "neutral", "neither here nor there", "neither a plus nor a minus",
        "unremarkable",
    )),
    (-1.5, "leak", (
        "a leak", "costing field position", "on the wrong side of the ledger",
        "a small drain",
    )),
    (-99.0, "liability", (
        "a liability", "genuinely costly", "one of the league's worse phases",
        "bleeding field position",
    )),
))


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


# Keyed by how much a unit's rate has moved between its first three games and
# its last three, in EPA per play, signed so that positive is always improving
# whichever side of the ball it describes.
TREND = Scale("trend", "at_least", (
    (0.10, "surging", (
        "clearly improving", "trending up hard", "on the way up",
        "moving in the right direction fast",
    )),
    # Tense-neutral throughout: these describe a span that may be this season
    # or a finished one, and "a little worse lately over 2025" is neither.
    (0.04, "improving", (
        "drifting upward", "quietly improving", "edging forward",
        "moving the right way",
    )),
    (-0.04, "steady", (
        "steady", "holding its level", "much as it was throughout",
        "going neither way",
    )),
    (-0.10, "slipping", (
        "drifting the wrong way", "sliding", "edging backwards",
        "moving the wrong way",
    )),
    (-99.0, "collapsing", (
        "falling away", "trending down hard", "getting worse quickly",
        "coming apart",
    )),
))

SCALES = {s.key: s for s in (TEAM_RANK, TEAM_VERDICT, UNIT_RANK, EDGE, PLAYER,
                             AVAILABILITY, SPECIAL_TEAMS, CONFIDENCE,
                             MARKET_GAP, TREND)}


# --------------------------------------------------------------------------
# Sentence shapes
# --------------------------------------------------------------------------
# Each template is a format string over named fields. Every template in a bank
# must be grammatical with every phrasing in the scale it pairs with, because
# the picker treats them as interchangeable. A test renders the whole cross
# product and checks it.

# The club is the subject in all of these, so they take TEAM_RANK.
TEAM_TEMPLATES = (
    "{subject} is {phrase} in {label} ({figure}, {rank})",
    "{label}: {subject} is {phrase} at {figure}, {rank}",
    "{subject} ranks {rank} in {label} at {figure} — {phrase}",
    "at {figure}, {subject} is {rank} in {label} — {phrase}",
    "{subject} sits {rank} in {label} ({figure}) — {phrase}",
    "in {label}, {subject} is {phrase}: {figure}, {rank}",
    "{subject}, {phrase} in {label}: {figure}, {rank}",
    "measured on {label}, {subject} is {phrase} — {figure}, {rank}",
)

# The metric is the subject in all of these, so they take TEAM_VERDICT.
TEAM_VERDICT_TEMPLATES = (
    "{label} for {subject}: {phrase} — {figure}, {rank}",
    "{label} is {phrase} for {subject}: {figure}, {rank}",
    "{label} is {phrase} for {subject} — {figure}, {rank}",
    "for {subject}, {label} is {phrase}: {figure}, {rank}",
    "{label}, {rank} for {subject}: {phrase} at {figure}",
)

UNIT_MATCHUP_TEMPLATES = (
    "{metric}: {offense} ({offense_rank}) against {defense} ({defense_rank}) "
    "projects {projection} against a league {league} — {phrase} for the "
    "{holder} {side}, worth {worth}",

    "{metric} goes to the {holder} {side} — {phrase}, worth {worth}. "
    "{offense} ranks {offense_rank}, {defense} {defense_rank}, and the meeting "
    "projects {projection} where the league makes {league}",

    "{offense} ({offense_rank}) meets {defense} ({defense_rank}) {preposition}: "
    "{projection} projected where the league makes {league} — {phrase} for the "
    "{holder} {side}, worth {worth}",

    "{metric}: {projection} projected against a league {league}. {offense} is "
    "{offense_rank} and {defense} is {defense_rank} — {phrase} for the "
    "{holder} {side}, worth {worth}",

    "{preposition_cap}, {offense} ({offense_rank}) against {defense} "
    "({defense_rank}) projects {projection} against a league {league}, "
    "{phrase} for the {holder} {side} and worth {worth}",

    "the meeting {preposition} projects {projection} where the league makes "
    "{league}: {offense} is {offense_rank}, {defense} {defense_rank} — "
    "{phrase} for the {holder} {side}, worth {worth}",
)

PLAYER_TEMPLATES = (
    "{player} is {phrase}: {label} {figure}, {percentile} percentile",
    "{player}: {label} {figure} — {phrase}, {percentile} percentile",
    "{possessive} {label} is {figure}, {percentile} percentile — {phrase}",
    "at {figure} {label}, {player} is {phrase} ({percentile} percentile)",
    "{player} is {phrase} — {label} {figure}, {percentile} percentile",
    "on {label}, {player} is {phrase}: {figure}, {percentile} percentile",
    "{player} sits at the {percentile} percentile in {label} ({figure}) — {phrase}",
)

# Used when the player's share of his unit's snaps is known. A card exists to
# explain a unit's number, so how much of that unit he actually is belongs in
# the sentence.
PLAYER_SHARE_TEMPLATES = (
    "{player}, on {share} of the unit's snaps, is {phrase}: {label} {figure}, "
    "{percentile} percentile",
    "{player} takes {share} of the unit's snaps and is {phrase} on {label}: "
    "{figure}, {percentile} percentile",
    "on {share} of the unit's snaps, {player} is {phrase} — {label} {figure}, "
    "{percentile} percentile",
)

# `{names}` already carries each man's designation, because a frame that
# supplied "out" or "missing" itself called a doubtful player ruled out.
HEALTH_TEMPLATES = (
    "{possessive} {unit} {verb} {phrase}: {availability} of {pronoun} usual "
    "snaps available, {names}",
    "{club} is {phrase} {preposition} — {availability} of the unit's usual "
    "snaps, with {names}",
    "{unit_cap}: {phrase} for {club} at {availability} of {pronoun} usual "
    "snaps, {names}",
    "with {names}, {possessive} {unit} {verb} {phrase} — {availability} of "
    "{pronoun} usual snaps",
)

# Two banks, because only the all-phases margin is stated per game over
# average. Saying "35.8% a game over average" of a punt-placement rate was
# simply false.
# The phase is the subject in every one of these. These phrasings describe a
# kicking game -- "a weapon", "a leak" -- so a frame that made the club the
# subject produced "TB is a genuine edge".
SPECIAL_TEAMS_MARGIN_TEMPLATES = (
    "{club} {phase} {verb} {phrase}: {figure} a game against average, {rank}",
    "{phase_cap} for {club} {verb} {phrase}: {figure} a game over average, "
    "{rank}",
    "{possessive} {phase} {verb} {rank} — {phrase}, {figure} a "
    "game against average",
)

# The individual phases are raw season totals -- never weighted, never shrunk
# -- so a sentence about one always names the span it rests on.
# A season total, not a per-game figure: `blend.TOTAL_COLUMNS` keeps these out
# of the weighting precisely because a one-game total and a seventeen-game
# total do not mix, so none of these frames says "a game".
SPECIAL_TEAMS_PHASE_TEMPLATES = (
    "{possessive} {phase} {verb} {phrase} {when}: {figure} EPA across the "
    "span, {rank}",
    "{phase_cap} {when}: {phrase} for {club}, {figure} EPA across the span, "
    "{rank}",
    "{when_cap}, {possessive} {phase} {verb} {rank} — {phrase}, {figure} EPA "
    "across the span",
)

SPECIAL_TEAMS_RATE_TEMPLATES = (
    "{phase_cap} for {club}: {phrase} at {figure}, {rank}",
    "{club} {phase} {verb} {phrase} — {figure}, {rank}",
    "{possessive} {phase} {verb} {rank} at {figure} — {phrase}",
)

# The chart and the snaps disagree in two directions, and they are different
# sentences: a listed starter who barely plays, and a rotation player the club
# does not list first anywhere.
DEPTH_LISTED_TEMPLATES = (
    "{club} lists {player} first {preposition}, but he has taken only {share} "
    "of the unit's snaps",
    "{slot_cap}: {player} is the listed starter for {club} on {share} of the "
    "unit's snaps",
    "{player} heads {possessive} chart {preposition}, having played {share} of "
    "the unit's snaps",
)

DEPTH_UNLISTED_TEMPLATES = (
    "{player} has taken {share} of the unit's snaps {preposition} for {club} "
    "without being listed first anywhere",
    "{slot_cap}: {player} plays {share} of the unit's snaps for {club} but is "
    "not the listed starter",
    "{club} does not list {player} first anywhere, though he has played "
    "{share} of the snaps {preposition}",
)

PROJECTION_TEMPLATES = (
    "{favorite} by {margin} over {underdog}, {confidence} to win — {phrase}",
    "the model makes {favorite} {margin} points better than {underdog}, with a "
    "{confidence} chance to win — {phrase}",
    "{phrase_cap}: {favorite} by {margin} over {underdog}, {confidence} to win",
)

# A report is built before kickoff, so the line it reads is the market's
# current one, not the close: "the market closed TB by 8.5" was false on every
# build. The held-out record is still measured against real closing lines.
MARKET_TEMPLATES = (
    "against a market line of {market}, the model makes it {model} — {phrase}",
    "the market has {market} and the model says {model}: {phrase}",
    "{phrase_cap} — {model} against a market line of {market}",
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
    "on the model's side of the line {rate} of the time across {games} — {verdict}",
    "across {games} held out with a gap of {band}, the result came in on the "
    "model's side of the line {rate} of the time — {verdict}",
    "gaps of {band} have gone the model's way {rate} of the time over {games} — "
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

TREND_TEMPLATES = (
    "{possessive} {side} {verb} {phrase} {when}: {recent} over the last three "
    "games against {baseline} over the first three",
    "{when_cap}, {possessive} {side} {verb} {phrase} — {recent} across the "
    "last three games against {baseline} across the first three",
    "{side_cap}, {club}: {phrase} {when}, {recent} over the last three games "
    "against {baseline} over the first three",
)

TEMPLATES = {
    "team": TEAM_TEMPLATES,
    "trend": TREND_TEMPLATES,
    "team_verdict": TEAM_VERDICT_TEMPLATES,
    "unit_matchup": UNIT_MATCHUP_TEMPLATES,
    "player": PLAYER_TEMPLATES,
    "player_share": PLAYER_SHARE_TEMPLATES,
    "health": HEALTH_TEMPLATES,
    "special_teams_margin": SPECIAL_TEAMS_MARGIN_TEMPLATES,
    "special_teams_phase": SPECIAL_TEAMS_PHASE_TEMPLATES,
    "special_teams_rate": SPECIAL_TEAMS_RATE_TEMPLATES,
    "projection": PROJECTION_TEMPLATES,
    "market": MARKET_TEMPLATES,
    "driver": DRIVER_TEMPLATES,
    "passer": PASSER_TEMPLATES,
    "scorer": SCORER_TEMPLATES,
    "market_sides": MARKET_SIDES_TEMPLATES,
    "disagreement": DISAGREEMENT_TEMPLATES,
    "depth_listed": DEPTH_LISTED_TEMPLATES,
    "depth_unlisted": DEPTH_UNLISTED_TEMPLATES,
}

# How a note joins the one before it, so a paragraph does not read as a list.
CONNECTIVES = {
    "lead": ("What decides it", "The game turns on this", "Start here",
             "The biggest gap on the board", "This is the matchup"),
    "next": ("Behind it", "Next", "After that", "Then", "Close behind"),
    "also": ("Also", "Worth noting", "Alongside that", "On top of that"),
    "but": ("Against that", "On the other hand", "Set against it",
            "In the other direction"),
}


# --------------------------------------------------------------------------
# Picking
# --------------------------------------------------------------------------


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

    def connective(self, kind: str, *, subject: str) -> str:
        return self.pick(CONNECTIVES[kind], subject=subject,
                         aspect=f"connective|{kind}")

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
