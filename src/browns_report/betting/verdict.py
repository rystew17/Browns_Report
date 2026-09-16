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

    @property
    def cleared(self) -> bool:
        return self.action == CLEARS


def spread(disagreement, *, break_even: float | None, live, p_model: float | None = None) -> Verdict:
    """A spread, judged on how gaps this size resolved held out.

    The side the model does not favor needs no record to refuse: the model's
    own number is already below what the price demands.
    """
    refused = below_price(p_model, break_even)
    if refused is not None:
        return refused
    if disagreement is None:
        return Verdict(UNMEASURED, "No", "There is no held-out record for a gap this size.")
    needed = break_even if break_even is not None else disagreement.BREAK_EVEN
    rate = disagreement.model_side_rate
    if rate < needed:
        return Verdict(BEHIND, "No",
                       f"Held out, gaps this size came in on the model's side {rate:.1%} of "
                       f"the time across {disagreement.games:,} games; this price needs "
                       f"{needed:.1%}.")
    if live is None or not live.enough:
        games = 0 if live is None else live.games
        return Verdict(UNMEASURED, "Not yet",
                       f"Held out it cleared the price, but the live closing-line record has "
                       f"{games} of the 200 games it needs.")
    if (live.toward_rate or 0) <= 0.5:
        return Verdict(BEHIND, "No", "Live, lines have not moved toward the model more often "
                                     "than away from it.")
    return Verdict(CLEARS, "Clears its record",
                   "Held out and live, this market has beaten the price. No stake is sized.")


def below_price(p_model: float | None, break_even: float | None) -> Verdict | None:
    """Refuse a side the model itself rates below what its price demands."""
    if p_model is not None and break_even is not None and p_model < break_even:
        return Verdict(BEHIND, "No", f"The model makes this side {p_model:.1%}, below the "
                                     f"{break_even:.1%} the price needs.")
    return None


def behind(reason: str, *, p_model: float | None = None,
           break_even: float | None = None) -> Verdict:
    """A measured market the model trails. A side the model rates below its
    price is refused on that plainer ground first."""
    return below_price(p_model, break_even) or Verdict(BEHIND, "No", reason)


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
