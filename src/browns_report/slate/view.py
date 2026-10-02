"""What a slate page shows, assembled from the rows the report already builds.

Nothing is computed here that the game preview does not already compute. The
condensing is a choice about what to print: the team strip, the unit
matchups, the whole projection, the three posted markets, who is out, and the
player medians. The pages the preview carries for their own sake (pass grids,
run lanes, special-teams phases, the player appendix, trend series) are left
to it.

The market block prints the three lines a reader asked for and stops there.
Our number sits beside the book's with the margin taken out, and no verdict is
drawn: the model trails the closing line held out, so a gap between the two is
a disagreement and the page says only that.
"""

from __future__ import annotations

from dataclasses import dataclass

from browns_report.betting import prices as prices_mod


@dataclass(frozen=True)
class MarketLine:
    """One posted market, our number beside it."""

    label: str
    selection: str            # what the line is on, in words
    line: str                 # the number as the book posts it
    price: str                # American odds, as posted
    book_probability: float | None   # the book's belief, margin removed
    our_probability: float | None    # ours, from the projection
    break_even: float | None         # what the price needs to be worth taking

    @property
    def gap(self) -> float | None:
        if self.our_probability is None or self.book_probability is None:
            return None
        return self.our_probability - self.book_probability


def _american(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "–"
    if number != number:  # NaN
        return "–"
    return f"{number:+.0f}".replace("-", "−")


def _number(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None


def _fair(first, second) -> tuple[float | None, float | None]:
    """Both sides' beliefs with the book's margin removed."""
    decimals = [prices_mod.american_to_decimal(p) for p in (first, second)]
    if any(d is None for d in decimals):
        return None, None
    fair = prices_mod.fair_probabilities(decimals)
    if fair is None:
        return None, None
    return fair[0], fair[1]


def _break_even(price) -> float | None:
    decimal = prices_mod.american_to_decimal(price) if _number(price) is not None else None
    return prices_mod.break_even_probability(decimal) if decimal else None


def _signed(value: float) -> str:
    return f"{value:+.1f}".replace("-", "−")


def market_lines(row, projection) -> list[MarketLine]:
    """The spread, the moneyline and the total, as the book posts them.

    `row` is the game's row of the projection history, which carries the
    schedule's lines and prices; `projection` is this game's projection, for
    the probability beside each one. A market with no price still prints its
    line, with the comparison columns empty: a missing price is not a zero.
    """
    if row is None:
        return []
    home = str(row["home_team"])
    away = str(row["away_team"])
    spread = _number(row.get("spread_line"))
    total = _number(row.get("total_line"))
    lines: list[MarketLine] = []

    if spread is not None:
        favorite, dog = (home, away) if spread >= 0 else (away, home)
        home_price, away_price = row.get("home_spread_odds"), row.get("away_spread_odds")
        fair_home, fair_away = _fair(home_price, away_price)
        cover = projection.cover_probability if projection is not None else None
        # The spread is quoted from the favorite's side, which is how a reader
        # reads it; the model's cover probability is the home team's, so the
        # away favorite's is its complement.
        if spread >= 0:
            book, ours, price = fair_home, cover, home_price
        else:
            book, ours, price = fair_away, (None if cover is None else 1 - cover), away_price
        lines.append(MarketLine(
            label="Spread", selection=f"{favorite} covers",
            line=f"{favorite} {_signed(-abs(spread))} ({dog} {_signed(abs(spread))})",
            price=_american(price), book_probability=book, our_probability=ours,
            break_even=_break_even(price)))

    home_ml, away_ml = row.get("home_moneyline"), row.get("away_moneyline")
    if _number(home_ml) is not None or _number(away_ml) is not None:
        fair_home, fair_away = _fair(home_ml, away_ml)
        win = projection.game.win_probability if projection is not None else None
        lines.append(MarketLine(
            label="Moneyline", selection=f"{home} wins",
            line=f"{home} {_american(home_ml)} · {away} {_american(away_ml)}",
            price=_american(home_ml), book_probability=fair_home, our_probability=win,
            break_even=_break_even(home_ml)))

    if total is not None:
        over_price, under_price = row.get("over_odds"), row.get("under_odds")
        fair_over, _fair_under = _fair(over_price, under_price)
        lines.append(MarketLine(
            label="Total", selection=f"over {total:g}",
            line=f"{total:g}", price=_american(over_price),
            book_probability=fair_over,
            our_probability=projection.over_probability if projection is not None else None,
            break_even=_break_even(over_price)))
    return lines


def game_row(history, game_id: str):
    """One game's row of the projection history, or None."""
    if history is None:
        return None
    rows = history[history["game_id"] == game_id]
    return rows.iloc[0] if len(rows) else None
