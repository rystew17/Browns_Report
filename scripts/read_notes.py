"""Read every written sentence in a built report, and lint it.

The notes are the part of this report a test can check least well: a sentence
can be perfectly well-formed and still read badly. So this prints them grouped
by the block they sit in -- which is how a reader meets them -- and flags the
mechanical faults that have actually reached a built page.

    python scripts/read_notes.py                    # every file in out/
    python scripts/read_notes.py out/2026-09-20_CLE-at-TB.html
    python scripts/read_notes.py out/slate/2026-wk04/*.html

Worth running against more than one game. Every regression in the voice so far
was found by building week 1, when neither club has played, or a game with
Cleveland at home -- never by re-reading the report already open:

    browns-report build --game-id 2026_01_CLE_JAX --as-of 2026-09-12T12:00-04:00 --no-live
    browns-report build --game-id 2026_03_CAR_CLE --no-live

And check the exit code. `browns-report build ... | tail -1` reports the
pipeline's status, not the build's, which hid a crash for several commits.
"""

from __future__ import annotations

import html as html_mod
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PAGES = {
    "pmatch": "Matchup",
    "pprof": "Team profiles",
    "punit1": "Offense vs defense (1)",
    "punit2": "Offense vs defense (2)",
    "phealth": "Depth and unit health",
    "pst": "Special teams",
    "pproj": "Projections",
    "pplayers": "Player appendix",
}

# The slate report's pages are collapsible <details> sections rather than
# tabs, and they close with </details>. Same cards inside, same rules.
SLATE_PAGES = {
    "s-game": "The game",
    "s-proj": "The projection",
    "s-units": "Unit matchups",
    "s-health": "Who is out",
    "s-players": "Player estimates",
    "s-record": "How the model has done",
}

# Each of these has reached a built report at least once.
DOUBLED = (" the the ", " a a ", " is is ", " of of ", " in in ", " for for ",
           " at at ", " an an ", " to to ", " and and ", " a an ", " an a ")


def _text(fragment: str) -> str:
    return html_mod.unescape(
        re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", fragment)).strip())


def sentences_by_page(doc: str) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    slate = 'class="sec"' in doc
    pages = SLATE_PAGES if slate else PAGES
    closer = "</details>" if slate else "</section>"
    for page_id, title in pages.items():
        parts = doc.split(f'id="{page_id}"', 1)
        if len(parts) < 2:
            continue
        body = parts[1].split(closer, 1)[0]
        said = []
        for card in re.findall(r'<div class="read"[^>]*>(.*?)</div>', body, re.S):
            said += [_text(p) for p in re.findall(r"<p>(.*?)</p>", card, re.S)]
        if said:
            found[title] = said
    return found


def problems(sentence: str) -> list[str]:
    faults = []
    lowered = sentence.lower()
    if "{" in sentence or "}" in sentence:
        faults.append("unfilled template field")
    if "  " in sentence:
        faults.append("double space")
    # The reader's rules (2026-09-17): no em dashes, and no efficiency figure
    # printed bare -- a number has to say what it means.
    if "—" in sentence:
        faults.append("em dash")
    if re.search(r"[+−-]0\.\d{3}", sentence):
        faults.append("bare EPA figure")
    if not sentence[:1].isupper():
        faults.append("does not open on a capital")
    if not sentence.rstrip().endswith((".", "?")):
        faults.append("no full stop")
    faults += [f"doubled word:{d.strip()}" for d in DOUBLED if d in lowered]
    # "across 169 games held-out games": the same noun twice with one word between.
    near = re.search(r"([a-z]{4,}?)s? [a-z-]+ s?", lowered)
    if near:
        faults.append(f"near-doubled word:{near.group(0)}")
    if re.search(r"over 20\d\d", lowered) and (" is " in lowered or " are " in lowered):
        faults.append("finished season in the present tense")
    # Per sentence, not per paragraph: the game note is several sentences, and
    # each may legitimately say "against a league +0.068".
    for clause in re.split(r"(?<=[.?]) ", sentence):
        for word in ("league", "position"):
            if clause.lower().count(word) > 1:
                faults.append(f"says {word!r} twice in one sentence")
    return faults


def review(path: Path) -> int:
    doc = path.read_text(encoding="utf-8")
    pages = sentences_by_page(doc)
    every = [s for said in pages.values() for s in said]
    print(f"\n{'=' * 70}\n{path.name}: {len(every)} sentences\n{'=' * 70}")
    for title, said in pages.items():
        print(f"\n-- {title} ({len(said)}) --")
        for sentence in said:
            print(f"  * {sentence}")

    faults = [(s, problems(s)) for s in every]
    faults = [(s, f) for s, f in faults if f]
    repeated = [s for s, n in Counter(every).items() if n > 1]
    print(f"\n{'-' * 70}")
    print(f"grammar faults: {len(faults)}   repeated sentences: {len(repeated)}")
    for sentence, found in faults:
        print(f"  [{', '.join(found)}] {sentence}")
    for sentence in repeated:
        print(f"  [printed twice] {sentence}")
    return len(faults) + len(repeated)


def main(argv: list[str]) -> int:
    targets = [Path(a) for a in argv[1:]] or sorted((ROOT / "out").glob("*.html"))
    if not targets:
        print("no built reports found; run `browns-report build` first")
        return 1
    return 1 if sum(review(path) for path in targets) else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main(sys.argv))
