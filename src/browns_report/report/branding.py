"""A club's own colours and marks, for the pages that show them.

nflverse publishes `teams_colors_logos`, so the look of a page comes from the
same corpus as its figures and arrives with the same provenance. Nothing here
is typed in by hand, and nothing is fetched at render time.

Two rules the rest of the report depends on:

**A club's colour is identity, never a judgement.** The rank scale is red for
good and blue for cold, chosen because the reader is red-green colorblind, and
a club's own red sitting in a data cell would read as a good rank. Club colour
belongs on a masthead, an edge or a bar that names a side; it never shades a
figure.

**A dark club colour needs light text and a pale one needs dark.** Las Vegas
is #000000 and Pittsburgh is #FFB612, and the same ink cannot sit on both, so
the contrast is computed per club rather than assumed.
"""

from __future__ import annotations

from dataclasses import dataclass

from browns_report.teams import BY_ABBR

# Only these columns are read, so a change to the rest of the file cannot
# break a page.
COLUMNS = ("team_abbr", "team_name", "team_nick", "team_color", "team_color2",
           "team_logo_espn", "team_wordmark")


@dataclass(frozen=True)
class Brand:
    """How one club is drawn."""

    abbr: str
    name: str
    nick: str
    primary: str
    secondary: str
    logo: str
    wordmark: str

    @property
    def ink(self) -> str:
        """Text that can be read on `primary`."""
        return "#ffffff" if _is_dark(self.primary) else "#111111"

    @property
    def vivid(self) -> str:
        """The club's colour where it has to be seen against the dark page.

        Las Vegas and Pittsburgh are #000000 and the Jets are nearly black: on
        a masthead that is the point, because the whole half is the colour,
        but a bar or a rule drawn in it simply disappears. Where the primary
        is too dark to read, the secondary stands in, and if that is dark too
        the primary is lifted toward white until it carries.
        """
        for candidate in (self.primary, self.secondary):
            if candidate and _luma(candidate) >= 0.22:
                return candidate
        return _lift(self.primary or "#311d00", 0.55)

    @property
    def shade(self) -> str:
        """The colour to put beside `primary` when two clubs meet.

        A few clubs share a primary close enough to each other that a split
        header would read as one block; the secondary separates them.
        """
        return self.secondary or self.primary


def _luma(hex_colour: str) -> float:
    """Perceived brightness, 0 for black and 1 for white (Rec. 709)."""
    value = (hex_colour or "").lstrip("#")
    if len(value) != 6:
        return 0.0
    try:
        r, g, b = (int(value[i:i + 2], 16) / 255 for i in (0, 2, 4))
    except ValueError:
        return 0.0
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _lift(hex_colour: str, amount: float) -> str:
    """The colour mixed toward white, for one too dark to be seen."""
    value = (hex_colour or "").lstrip("#")
    if len(value) != 6:
        return "#9a9a9a"
    try:
        channels = [int(value[i:i + 2], 16) for i in (0, 2, 4)]
    except ValueError:
        return "#9a9a9a"
    return "#" + "".join(f"{int(c + (255 - c) * amount):02x}" for c in channels)


def _is_dark(hex_colour: str) -> bool:
    """Whether white text reads on this colour."""
    return _luma(hex_colour) < 0.6


def _fallback(abbr: str) -> Brand:
    club = BY_ABBR.get(abbr)
    return Brand(abbr=abbr, name=club.name if club else abbr,
                 nick=club.nickname if club else abbr,
                 primary="#311d00", secondary="#5f554b", logo="", wordmark="")


def load(corpus) -> dict[str, Brand]:
    """Every club's colours and marks, by abbreviation.

    A missing or unreadable table is not a reason to fail a build: the pages
    fall back to the report's own brown and drop the marks, which looks plain
    and says everything it otherwise would.
    """
    try:
        frame = corpus.read("teams")
    except Exception:  # noqa: BLE001 -- a page without logos still reports
        return {abbr: _fallback(abbr) for abbr in BY_ABBR}

    brands: dict[str, Brand] = {}
    for row in frame.itertuples():
        abbr = str(getattr(row, "team_abbr", "") or "")
        if not abbr:
            continue
        brands[abbr] = Brand(
            abbr=abbr,
            name=str(getattr(row, "team_name", "") or abbr),
            nick=str(getattr(row, "team_nick", "") or abbr),
            primary=str(getattr(row, "team_color", "") or "#311d00"),
            secondary=str(getattr(row, "team_color2", "") or ""),
            logo=str(getattr(row, "team_logo_espn", "") or ""),
            wordmark=str(getattr(row, "team_wordmark", "") or ""))
    for abbr in BY_ABBR:
        brands.setdefault(abbr, _fallback(abbr))
    return brands


def pair(brands: dict[str, Brand], away: str, home: str) -> tuple[Brand, Brand]:
    """Both clubs of a game, with the second nudged if the two would clash.

    Kansas City against Arizona is red on red; a split header of two reds is
    one red block with two logos on it. When the primaries are close, the home
    club takes its secondary so the join is still a join.
    """
    first = brands.get(away) or _fallback(away)
    second = brands.get(home) or _fallback(home)
    if _close(first.primary, second.primary) and second.secondary:
        second = Brand(**{**second.__dict__, "primary": second.secondary})
    return first, second


def _close(one: str, two: str, *, limit: int = 110) -> bool:
    """Whether two colours are near enough to read as the same."""
    def channels(value: str):
        value = (value or "").lstrip("#")
        if len(value) != 6:
            return None
        return [int(value[i:i + 2], 16) for i in (0, 2, 4)]

    a, b = channels(one), channels(two)
    if a is None or b is None:
        return False
    return sum(abs(x - y) for x, y in zip(a, b)) < limit
