"""Every priced selection ends in a decision, and the decision carries its reason.

Three outcomes, and on this report all of them are "no" for now:

**Measured, and behind.** The model has a held-out record for this market and
it does not clear the price. Game lines are here: the margin model trails the
closing line, and where it disagrees with the line most it is wrong most.

**Not measured.** No record against these prices exists yet. Player props are
here until enough logged lines have been graded; the verdict says how many.

**Clears its record.** Reserved for a market whose held-out record *and* live
record both beat the price. No stake is sized here -- that waits for a record
long enough to size one from.

The wording avoids certainty because nothing earns it.
"""

from __future__ import annotations

from dataclasses import dataclass

DISCLAIMER = "Not Gambling Advice"

BEHIND = "behind"
UNMEASURED = "unmeasured"
CLEARS = "clears"


@dataclass(frozen=True)
class Verdict:
    action: str
    label: str
    reason: str
    # The probability the held-out record supports for this side -- the number
    # the decision is made on, and the one the page shows as "Record says".
    p_record: float | None = None

    @property
    def cleared(self) -> bool:
        return self.action == CLEARS


def _band(low: float, high: float | None) -> str:
    if high is None:
        return f"{low:g} or more points"
    if low == 0:
        return f"less than {high:g} points"
    return f"{low:g} to {high:g} points"


def spread(disagreement, *, break_even: float | None, live, p_model: float,
           model_side: bool) -> Verdict:
    """A spread, judged on what the held-out record says, not the model's number.

    The model's own probability is over-confident exactly where it disagrees
    with the line: held out, when it disagreed by 4.5 to 6 points its side
    covered 49.1% of the time, whatever probability it gave. So the decision is
    made on that record -- the model's side covers at the band's rate, the
    other side at the rest -- and the reason says so in one sentence, with the
    model's number, the record and the price side by side. Showing 69.6%
    against a 52.8% break-even and then refusing on a third figure read as a
    contradiction.
    """
    if disagreement is None:
        return Verdict(UNMEASURED, "No", f"The model makes this side {p_model:.1%}, but there is "
                                         f"no held-out record for a gap this size to trust it on.")
    rate = disagreement.model_side_rate
    p_record = rate if model_side else 1 - rate
    needed = break_even if break_even is not None else disagreement.BREAK_EVEN
    band, games = _band(disagreement.low, disagreement.high), f"{disagreement.games:,}"
    if p_record < needed:
        if model_side:
            reason = (f"The model makes this side {p_model:.1%}, but when it has disagreed with "
                      f"the line by {band}, its side covered only {rate:.1%} of {games} games "
                      f"held out. That record is the honest estimate, and it is below the "
                      f"{needed:.1%} this price needs.")
        else:
            reason = (f"The model makes this side {p_model:.1%}. Against the model, when it has "
                      f"disagreed with the line by {band}, this side covered {p_record:.1%} of "
                      f"{games} games held out: still below the {needed:.1%} this price needs.")
        return Verdict(BEHIND, "No", reason, p_record)
    if live is None or not live.enough:
        played = 0 if live is None else live.games
        return Verdict(UNMEASURED, "Not yet",
                       f"Held out, this side covered {p_record:.1%} at gaps of {band}, clear of "
                       f"the {needed:.1%} the price needs, but the live closing-line record has "
                       f"{played} of the 200 games it needs.", p_record)
    if (live.toward_rate or 0) <= 0.5:
        return Verdict(BEHIND, "No", "Held out this side clears the price, but live, lines have "
                                     "not moved toward the model more often than away from it.",
                       p_record)
    return Verdict(CLEARS, "Clears its record",
                   "Held out and live, this market has beaten the price. No stake is sized.",
                   p_record)


def market_better(*, p_model: float, p_fair: float | None, break_even: float | None,
                  evidence: str) -> Verdict:
    """A market where, held out, the book's own belief beat the model's.

    Then the book's belief is the better estimate of this side, and it is below
    the break-even by the size of the book's margin, so the answer is no for
    both sides -- said with the model's number, the book's and the price in one
    sentence.
    """
    if p_fair is None or break_even is None:
        return Verdict(BEHIND, "No", f"The model makes this side {p_model:.1%}, but {evidence}.")
    if p_model > p_fair:
        opening = f"The model makes this side {p_model:.1%}, but held out {evidence}, so the "
        closing = "and it is below"
    else:
        # The model is even less keen than the book, so "but" would argue with
        # nothing; the book's higher figure still falls short.
        opening = f"The model makes this side only {p_model:.1%}. Held out {evidence}, so the "
        closing = "and even that is below"
    return Verdict(BEHIND, "No",
                   f"{opening}book's {p_fair:.1%} is the better estimate, {closing} the "
                   f"{break_even:.1%} this price needs.", p_fair)


def prop(record) -> Verdict:
    """A player prop, judged on the graded record of logged lines."""
    if record is None or not record.measured:
        graded = 0 if record is None else record.graded
        return Verdict(UNMEASURED, "Not measured",
                       f"{graded} of the 300 graded lines this market needs before its record "
                       f"means anything.")
    beats_book = (record.market_log_loss is None
                  or (record.model_log_loss is not None
                      and record.model_log_loss < record.market_log_loss))
    if not beats_book or record.flat_return is None or record.flat_return <= 0:
        return Verdict(BEHIND, "No", "Graded, the model has not beaten this market's prices.")
    return Verdict(CLEARS, "Clears its record",
                   "Graded, the model has beaten this market's prices. No stake is sized.")


def summary(game_verdicts: list[Verdict], prop_verdicts: list[Verdict]) -> str:
    """One line for the top of the page. Nothing to bet has to read as the
    system working, not as a page that failed to load."""
    everything = [*game_verdicts, *prop_verdicts]
    if not everything:
        return "No prices to compare for this game yet."
    cleared = [v for v in everything if v.cleared]
    if cleared:
        return f"{len(cleared)} of {len(everything)} priced selections clear their record."
    parts = []
    if game_verdicts:
        parts.append("the game lines are measured and the model is behind them")
    unmeasured = sum(1 for v in prop_verdicts if v.action == UNMEASURED)
    if unmeasured:
        parts.append(f"{unmeasured} player prop{'' if unmeasured == 1 else 's'} "
                     f"{'is' if unmeasured == 1 else 'are'} not yet measured")
    return "Nothing to bet: " + " and ".join(parts) + "."
