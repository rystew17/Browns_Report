"""Every `var(--x)` in the report must resolve to a declared custom property.

Carried over from guards-report. An undefined `var()` does not fall back: it
voids the whole declaration at computed-value time, silently. The template and
the Python that emits inline SVG are checked together, because the SVG borrows
the same variables and fails the same way.
"""

from __future__ import annotations

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "browns_report" / "report"
# One stylesheet serves every page, so it lives in its own partial; the
# templates that include it are checked against it.
STYLE = SRC / "templates" / "_style.html"
TEMPLATE = SRC / "templates" / "report.html"
SLATE = SRC / "templates" / "slate_game.html"
SLATE_INDEX = SRC / "templates" / "slate_index.html"
TEMPLATES = [TEMPLATE, SLATE, SLATE_INDEX]
PYTHON = [SRC / "format.py", SRC / "render_html.py"]

USE = re.compile(r"var\(\s*(--[a-z0-9-]+)")
DECLARE = re.compile(r"(?:^|[{;\s])(--[a-z0-9-]+)\s*:")


def declared() -> set[str]:
    css = STYLE.read_text(encoding="utf-8")
    return {name for name in DECLARE.findall(css)
            if not re.search(rf"var\(\s*{re.escape(name)}\s*:", css)}


def test_the_check_sees_a_real_palette():
    names = declared()
    assert len(names) > 15, sorted(names)
    assert "--ink" in names and "--accent" in names


def _hex(css: str, token: str) -> tuple[int, int, int]:
    value = re.search(rf"{token}\s*:\s*#([0-9a-f]{{6}})", css).group(1)
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))


def test_the_good_and_bad_tints_stay_apart_without_green_vs_red():
    """Good is red and bad is blue, never green and red.

    The reader is red-green colorblind, so the two ends must differ on
    something other than the red-green axis. That vision keeps the blue
    channel, so a red/blue scale stays readable where any green/red pair
    collapses. Two earlier palettes failed here: near-white tints (#edf6f1 /
    #fceeec), then a light peach that still read as green.
    """
    css = STYLE.read_text(encoding="utf-8")
    for good, bad in (("--t-good", "--t-poor"), ("--t-elite", "--t-worst"),
                      ("--good-bg", "--bad-bg")):
        blue_gap = abs(_hex(css, good)[2] - _hex(css, bad)[2])
        assert blue_gap >= 25, f"{good} and {bad} differ by {blue_gap} on blue alone"


def test_every_referenced_variable_is_declared():
    known = declared()
    missing = {
        f"{path.name}: {name}"
        for path in (STYLE, *TEMPLATES, *PYTHON)
        for name in set(USE.findall(path.read_text(encoding="utf-8"))) - known
    }
    assert not missing, "undefined var() silently voids the declaration:\n  " + "\n  ".join(sorted(missing))


def test_a_phone_drops_the_same_columns_the_template_marks():
    """The narrow layout is CSS, so nothing else can test it: this holds the
    rules that make 85 tables fit a 375px screen, and the classes they act on.

    Checked in the browser pane at 375px on 2026-10-01: every table fits, and
    at 1280px none of these rules apply.
    """
    html = TEMPLATE.read_text(encoding="utf-8")
    narrow = "".join(STYLE.read_text(encoding="utf-8").split("@media (max-width:900px)")[1:])
    assert '{% include "_style.html" %}' in html, "the report must include the shared stylesheet"
    for rule in ("th.win, td.win, td.raw { display:none; }",
                 "thead tr.groups { display:none; }",
                 ".narrow-cell { display:table-cell; }",
                 ".narrow-only-inline { display:inline; }",
                 ".wide-only { display:none; }"):
        assert rule in narrow, rule
    # The classes those rules act on are actually used.
    for marker in ('class="n win"', 'narrow-cell"', 'tr class="groups"',
                   'class="wide-only"', 'class="narrow-only-inline"', "narrow_note("):
        assert marker in html, marker
    # And a column hidden on a phone always has a header hidden with it: a
    # hidden cell under a visible header shifts every label along the row.
    assert html.count('{{ raw(') == 6 and html.count('class="n win"') >= 6


def test_a_table_is_never_laid_out_as_a_grid():
    """`display:grid` on a <table> makes thead and tbody independent grid
    items: the header row sizes itself to its own text and the rows beneath it
    to theirs, so every label ends up over the wrong column.

    `.board` carried that declaration from the six-card design Stage 3
    replaced with one table, and it was scrambling the matchup board on the
    preview as well as on the slate's pages.
    """
    css = STYLE.read_text(encoding="utf-8")
    table_classes = set()
    for path in TEMPLATES:
        html = path.read_text(encoding="utf-8")
        for attrs in re.findall(r"<table[^>]*class=\"([^\"]+)\"", html):
            table_classes.update(attrs.split())
    assert table_classes, "no classed tables found; this check would pass vacuously"
    for name in sorted(table_classes):
        for rule in re.findall(rf"(?:^|\}}|\n)\s*[^{{}}\n]*\.{re.escape(name)}\b[^{{}}]*\{{([^}}]*)\}}", css):
            assert "display:grid" not in rule.replace(" ", ""), \
                f"a table carries .{name}, which sets display:grid"


def test_a_column_hidden_on_a_phone_hides_its_header_with_it():
    """`th.win` hides a header and `td.raw` hides its cells; there is no rule
    for `th.raw`. Spelling a header that way leaves it on the page with its
    column gone, and every figure in the row lands one column to the left of
    its name. That reached the slate's team stats table.
    """
    narrow = "".join(STYLE.read_text(encoding="utf-8").split("@media (max-width:900px)")[1:])
    hidden_headers = {"win"} & set(re.findall(r"th\.(\w+)", narrow))
    assert hidden_headers == {"win"}, "the rule that hides a header has changed"
    for path in TEMPLATES:
        html = path.read_text(encoding="utf-8")
        for attrs in re.findall(r"<th[^>]*class=\"([^\"]+)\"", html):
            assert "raw" not in attrs.split(), \
                f"{path.name}: a header hides with 'win', not 'raw' ({attrs})"
