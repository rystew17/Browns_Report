"""Formatting for the report. Formats; never computes.

A value that is not computable renders as a dash, never as zero: a team with
no red-zone trips has an undefined red-zone rate, not a 0.0% one. That covers
None, NaN, infinities, pandas' NA, Jinja's Undefined and blank strings alike.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Sequence
from zoneinfo import ZoneInfo

from jinja2 import Undefined
from markupsafe import Markup

EMPTY = "–"
MINUS = "−"
EASTERN = ZoneInfo("America/New_York")

# Pass-grid cells: shade by EPA per attempt once a cell has enough throws.
GRID_MIN_ATTEMPTS = 5
GRID_SHADE_EPA = 0.25

# Run lanes: a narrower EPA band than passing, and a lane needs fewer carries.
RUN_MIN_CARRIES = 4
RUN_SHADE_EPA = 0.10


def missing(value: Any) -> bool:
    if value is None or isinstance(value, Undefined):
        return True
    if isinstance(value, str):
        return value.strip() == ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isnan(number) or math.isinf(number)


def _signed(number: float, digits: int) -> str:
    text = f"{abs(number):.{digits}f}"
    if float(text) == 0:
        return text
    return ("+" if number > 0 else MINUS) + text


def epa(value: Any, digits: int = 3) -> str:
    """Signed EPA: +0.123, −0.206."""
    return EMPTY if missing(value) else _signed(float(value), digits)


def pct(value: Any, digits: int = 1) -> str:
    """A 0-1 rate as a percentage: 0.4312 -> 43.1%."""
    return EMPTY if missing(value) else f"{float(value) * 100:.{digits}f}%"


def points(value: Any, digits: int = 1) -> str:
    """Signed percentage points, for figures already on a 0-100 scale (CPOE, PROE)."""
    return EMPTY if missing(value) else _signed(float(value), digits)


def number(value: Any, digits: int = 1) -> str:
    return EMPTY if missing(value) else f"{float(value):.{digits}f}"


def integer(value: Any) -> str:
    return EMPTY if missing(value) else f"{int(round(float(value))):,}"


def seconds(value: Any) -> str:
    return EMPTY if missing(value) else f"{float(value):.1f}s"


def yards(value: Any) -> str:
    return EMPTY if missing(value) else f"{float(value):.1f}"


def signed_number(value: Any, digits: int = 1) -> str:
    return EMPTY if missing(value) else _signed(float(value), digits)


def worth(matchup: Any) -> str:
    """What a matchup gap is worth, in units a reader can use.

    EPA matchups convert to points per game (the gap times the unit's plays
    per game). Rate matchups are already readable, so they show the gap in
    percentage points. The sign always favors the offense.
    """
    if matchup.delta is None:
        return EMPTY
    if matchup.worth is not None:
        return f"{_signed(matchup.worth, 1)} pts/game"
    if matchup.spec.kind == "pct":
        # A no-break space: the cell may wrap between the figure and its unit,
        # never inside the unit itself.
        return f"{_signed(matchup.delta * 100, 1)} pct\u00a0pts"
    return _signed(matchup.delta, 3)


def worth_unsigned(matchup: Any) -> str:
    """What a gap is worth, for whoever holds it.

    `worth` signs the figure to favor the offense, so a defense's edge prints
    negative -- "worth -7.5 pts/game to TB" for the side that *gains* it. Any
    sentence or cell that names the holder wants this instead.
    """
    return worth(matchup).replace(MINUS, "").replace("+", "")


def clock(value: Any) -> str:
    """Seconds as minutes and seconds: 1812 -> 30:12."""
    if missing(value):
        return EMPTY
    minutes, seconds = divmod(int(round(float(value))), 60)
    return f"{minutes}:{seconds:02d}"


KINDS = {
    "epa": epa,
    "epa2": lambda v: epa(v, 2),
    "pct": pct,
    "pct0": lambda v: pct(v, 0),
    "points": points,
    "number": number,
    "number2": lambda v: number(v, 2),
    "integer": integer,
    "seconds": seconds,
    "yards": yards,
    "signed": signed_number,
    "signed0": lambda v: signed_number(v, 0),
    "clock": clock,
}


def value(v: Any, kind: str) -> str:
    return KINDS[kind](v)


def ordinal(rank: Any) -> str:
    """1 -> 1st, 12 -> 12th, 22 -> 22nd."""
    if missing(rank):
        return EMPTY
    n = int(rank)
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def rank_tier(rank: Any, teams: Any, direction: bool | None) -> str:
    """CSS class for a rank, by where it sits in its own field.

    Five steps rather than two, because "top quarter" and "everything else"
    hides the difference between first and eighth. Metrics with no good
    direction are never colored -- there is nothing to be good at.
    """
    if direction is None or missing(rank) or missing(teams) or int(teams) < 4:
        return ""
    share = (int(rank) - 0.5) / int(teams)
    if share <= 0.10:
        return "t-elite"
    if share <= 0.30:
        return "t-good"
    if share >= 0.90:
        return "t-worst"
    if share >= 0.70:
        return "t-poor"
    return "t-mid"


def level_tier(value: Any, *, elite: float, good: float,
               bad: float, worst: float) -> str:
    """The same five steps for a figure with no field to rank it in.

    Every threshold is passed in, because the sensible cut for availability
    (99% is ordinary, 90% is a crisis) is nothing like the cut for a points-
    per-game edge, and deriving one from the other only hides the judgement.
    """
    if missing(value):
        return ""
    number = float(value)
    if number >= elite:
        return "t-elite"
    if number >= good:
        return "t-good"
    if number <= worst:
        return "t-worst"
    if number <= bad:
        return "t-poor"
    return "t-mid"


# What a unit-matchup gap is worth, in the units the cell already prints.
# Points per game and percentage points get their own bands rather than one
# being converted into the other by an invented exchange rate.
WORTH_POINT_BANDS = (4.0, 1.5, -1.5, -4.0)
WORTH_RATE_BANDS = (12.0, 4.0, -4.0, -12.0)


def worth_tier(matchup: Any) -> str:
    """Color a matchup gap on the same scale `worth()` prints it."""
    if matchup.delta is None:
        return ""
    if matchup.worth is not None:
        number, bands = float(matchup.worth), WORTH_POINT_BANDS
    elif matchup.spec.kind == "pct":
        number, bands = float(matchup.delta) * 100, WORTH_RATE_BANDS
    else:
        return ""
    elite, good, bad, worst = bands
    return level_tier(number, elite=elite, good=good, bad=bad, worst=worst)


def _shade(value: Any, count: Any, minimum: int, threshold: float,
           good_when_high: bool) -> str:
    """Shade a cell by a per-play value, once it rests on enough plays.

    `good_when_high` is False for a unit's "allowed" grid, where a high EPA is
    the defense being beaten. The rest of the report already colors a defense
    from the defense's side -- 1st allows the least -- and without this the
    grids alone read backwards: a defense's worst cells came out as its best.
    """
    if missing(count) or int(count) == 0:
        return "g-empty"
    if int(count) < minimum or missing(value):
        return "g-low"
    number = float(value) if good_when_high else -float(value)
    if number >= threshold:
        return "g-pos"
    if number <= -threshold:
        return "g-neg"
    return "g-mid"


def grid_class(epa_per_attempt: Any, attempts: Any, *,
               good_when_high: bool = True) -> str:
    return _shade(epa_per_attempt, attempts, GRID_MIN_ATTEMPTS, GRID_SHADE_EPA,
                  good_when_high)


def lane_class(epa_per_carry: Any, carries: Any, *,
               good_when_high: bool = True) -> str:
    """The same shading for a run lane. Runs turn over a narrower band of EPA
    than passes, so the threshold is lower; a lane also needs fewer carries
    before it says anything."""
    return _shade(epa_per_carry, carries, RUN_MIN_CARRIES, RUN_SHADE_EPA,
                  good_when_high)


def kickoff_et(moment: datetime | None) -> str:
    if moment is None:
        return "Kickoff time TBD"
    local = moment.astimezone(EASTERN)
    return local.strftime("%a %b %-d · %-I:%M %p ET") if hasattr(local, "strftime") and _supports_dash() \
        else f"{local:%a %b} {local.day} · {local.hour % 12 or 12}:{local:%M %p} ET"


def _supports_dash() -> bool:
    # %-d is a glibc extension; Windows strftime rejects it.
    try:
        datetime(2026, 1, 5).strftime("%-d")
        return True
    except ValueError:
        return False


def stamp(text: Any) -> str:
    """An ISO timestamp as Eastern clock time, for the audit table."""
    if missing(text):
        return EMPTY
    moment = text if isinstance(text, datetime) else datetime.fromisoformat(str(text))
    local = moment.astimezone(EASTERN)
    return f"{local:%Y-%m-%d} {local.hour % 12 or 12}:{local:%M:%S %p}"


def sparkline(values: Sequence[Any], *, width: int = 150, height: int = 30) -> Markup:
    """A line through the finite values, with a zero line when zero is in range.

    Colors come from the stylesheet's variables so the chart follows the
    report's palette.
    """
    points_ = [(i, float(v)) for i, v in enumerate(values) if not missing(v)]
    if len(points_) < 2:
        return Markup("")
    lo = min(v for _, v in points_)
    hi = max(v for _, v in points_)
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    span = hi - lo or 1.0
    step = (width - 4) / max(1, len(values) - 1)

    def y(v: float) -> float:
        return 2 + (height - 4) * (1 - (v - lo) / span)

    path = " ".join(f"{2 + i * step:.1f},{y(v):.1f}" for i, v in points_)
    zero = y(0.0)
    last_x, last_y = 2 + points_[-1][0] * step, y(points_[-1][1])
    return Markup(
        f'<svg class="spark" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="trend over {len(points_)} games">'
        f'<line x1="2" x2="{width - 2}" y1="{zero:.1f}" y2="{zero:.1f}" '
        f'stroke="var(--border-hi)" stroke-dasharray="2 2"/>'
        f'<polyline points="{path}" fill="none" stroke="var(--accent)" stroke-width="1.6" '
        f'stroke-linejoin="round" stroke-linecap="round"/>'
        f'<circle cx="{last_x:.1f}" cy="{last_y:.1f}" r="2.4" fill="var(--accent-2)"/></svg>'
    )
