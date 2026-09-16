"""Whether a props pull may spend credits. Pure decisions, no I/O.

One key serves two reports on a 500-credit month, so every paid request has to
pass four rules, checked in this order because each names a cheaper answer
than the next:

1. **Before kickoff only.** After kickoff the books post in-play prices that
   move with the score; compared against a pregame projection they manufacture
   edges (the Guardians report once recommended almost 8% of bankroll on one).
2. **One pull per window per game.** A rebuild inside a window reuses the
   snapshot already taken. Rebuilding a page is free; re-pulling it is how a
   quota drains without anyone deciding to spend it.
3. **A monthly cap for this report alone**, counted from its own pull log, so
   the Browns can never take more than their share whatever the API says is
   left.
4. **A reserve floor.** The remaining allowance -- read from the free events
   call made just before -- must stay above the reserve after this pull, so
   the Guardians report is never the one that finds the account empty.

Windows are measured back from kickoff rather than by weekday, because a
Thursday or Monday game moves the whole week.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

# (name, earliest hours before kickoff, latest hours before kickoff). The four
# match the build cadence: the midweek preview, the late-week build after the
# final injury report, the game-day build, and a closing snapshot.
WINDOWS = (
    ("midweek", 60.0, None),
    ("late-week", 6.0, 60.0),
    ("pregame", 0.5, 6.0),
    ("close", 0.0, 0.5),
)
RESERVE_CREDITS = 100
MONTHLY_CAP = 120


@dataclass(frozen=True)
class Decision:
    allowed: bool
    window: str | None
    reason: str


def window_for(now: datetime, kickoff: datetime) -> str | None:
    """The build window `now` falls in, or None once the game has started."""
    hours = (kickoff - now).total_seconds() / 3600
    if hours <= 0:
        return None
    for name, low, high in WINDOWS:
        if hours >= low and (high is None or hours < high):
            return name
    return None


def month_spend(pulls, now: datetime) -> int:
    """Credits this report's own log says it spent in `now`'s calendar month."""
    total = 0
    for pull in pulls:
        when = pull["pulled_at"]
        if when.year == now.year and when.month == now.month:
            total += int(pull.get("credits_last") or 0)
    return total


def decide(*, now: datetime, kickoff: datetime, game_id: str, pulls: list[dict],
           remaining: int | None, cost: int, reserve: int = RESERVE_CREDITS,
           cap: int = MONTHLY_CAP) -> Decision:
    window = window_for(now, kickoff)
    if window is None:
        return Decision(False, None, "the game has kicked off; in-play prices are not "
                                     "comparable to a pregame projection")
    if any(p["game_id"] == game_id and p["window"] == window for p in pulls):
        return Decision(False, window, f"the {window} snapshot for this game already exists "
                                       f"and is reused")
    spent = month_spend(pulls, now)
    if spent + cost > cap:
        return Decision(False, window, f"this report has spent {spent} of its {cap}-credit "
                                       f"monthly cap")
    if remaining is None:
        return Decision(False, window, "the remaining allowance is unknown, so nothing is "
                                       "spent")
    if remaining - cost < reserve:
        return Decision(False, window, f"{remaining} credits remain and a pull would leave "
                                       f"fewer than the {reserve}-credit reserve")
    return Decision(True, window, f"{window} window, {remaining} credits remaining, "
                                  f"{spent} spent this month")


def hours_before(kickoff: datetime, hours: float) -> datetime:
    return kickoff - timedelta(hours=hours)
