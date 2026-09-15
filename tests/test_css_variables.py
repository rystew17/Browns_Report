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
TEMPLATE = SRC / "templates" / "report.html"
PYTHON = [SRC / "format.py", SRC / "render_html.py"]

USE = re.compile(r"var\(\s*(--[a-z0-9-]+)")
DECLARE = re.compile(r"(?:^|[{;\s])(--[a-z0-9-]+)\s*:")


def declared() -> set[str]:
    css = TEMPLATE.read_text(encoding="utf-8")
    return {name for name in DECLARE.findall(css)
            if not re.search(rf"var\(\s*{re.escape(name)}\s*:", css)}


def test_the_check_sees_a_real_palette():
    names = declared()
    assert len(names) > 15, sorted(names)
    assert "--ink" in names and "--accent" in names


def test_every_referenced_variable_is_declared():
    known = declared()
    missing = {
        f"{path.name}: {name}"
        for path in (TEMPLATE, *PYTHON)
        for name in set(USE.findall(path.read_text(encoding="utf-8"))) - known
    }
    assert not missing, "undefined var() silently voids the declaration:\n  " + "\n  ".join(sorted(missing))
