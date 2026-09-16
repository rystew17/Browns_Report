"""English mechanics for the written notes.

Sentences are assembled from parts -- a club, a unit label, a count, a list of
names -- and the joins are where prose breaks. "CLE's quarterback are at
89.6%", "3 percentile", "with A, B out": each of those reached the page. The
rules live here, tested once, instead of being re-improvised at every call.

Nothing here decides *what* to say. It only makes the saying grammatical.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

# Counts this small read as words in prose: "one game", not "1 game". Above
# it, figures read better as digits -- "23 sacks" beats "twenty-three sacks".
WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven",
         "eight", "nine", "ten")
WORD_LIMIT = len(WORDS) - 1

# Words whose written form disagrees with their sound. "an EPA" because the
# letter E is said "ee"; "a one-score game" because "one" is said "wun".
SOUNDED_VOWEL = ("hour", "honest", "honor")
SOUNDED_CONSONANT = ("one", "once", "united", "unit", "universal", "european",
                     "useful", "usual", "user")
# Initialisms that open on a consonant letter but are read as a vowel.
VOWEL_LETTERS = set("AEFHILMNORSX")


def missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isnan(number) or math.isinf(number)


def number_word(count: Any, *, limit: int = WORD_LIMIT) -> str:
    """A small count as a word, a larger one as digits."""
    if missing(count):
        return ""
    number = int(round(float(count)))
    if 0 <= number <= limit:
        return WORDS[number]
    return f"{number:,}"


def ordinal(number: Any) -> str:
    """1 -> 1st, 12 -> 12th, 23 -> 23rd."""
    if missing(number):
        return ""
    n = int(round(float(number)))
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def count_of(count: Any, singular: str, plural_form: str | None = None,
             *, as_word: bool = True) -> str:
    """"one game", "two games", "23 sacks"."""
    if missing(count):
        return ""
    number = int(round(float(count)))
    noun = singular if abs(number) == 1 else (plural_form or singular + "s")
    figure = number_word(number) if as_word else f"{number:,}"
    return f"{figure} {noun}"


def article(word: str) -> str:
    """"a" or "an", decided by sound rather than by spelling."""
    cleaned = word.strip().lstrip("([\"'")
    if not cleaned:
        return "a"
    first_word = cleaned.split()[0].strip(".,;:")
    lowered = first_word.lower()
    if lowered.startswith(SOUNDED_CONSONANT):
        return "a"
    if lowered.startswith(SOUNDED_VOWEL):
        return "an"
    # An initialism is read letter by letter: "an EPA edge", "a TD".
    if first_word.isupper() and len(first_word) > 1:
        return "an" if first_word[0] in VOWEL_LETTERS else "a"
    return "an" if lowered[0] in "aeiou" else "a"


def with_article(word: str) -> str:
    return f"{article(word)} {word}"


def oxford(items: Iterable[str], conjunction: str = "and") -> str:
    """"A", "A and B", "A, B and C" -- no comma before a two-item join."""
    parts = [str(item) for item in items if str(item).strip()]
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} {conjunction} {parts[1]}"
    return ", ".join(parts[:-1]) + f" {conjunction} {parts[-1]}"


def oxford_capped(items: Sequence[str], limit: int, *, noun: str = "other",
                  conjunction: str = "and") -> str:
    """The first few by name, then a count -- "A, B and three others".

    Truncating a list silently, as `names[:2]` did, tells the reader two
    players are out when five are.
    """
    parts = [str(item) for item in items if str(item).strip()]
    if len(parts) <= limit:
        return oxford(parts, conjunction)
    rest = len(parts) - limit
    return oxford([*parts[:limit], count_of(rest, noun)], conjunction)


def is_plural(label: str) -> bool:
    """Whether a unit label takes a plural verb.

    The unit labels run both ways -- "Quarterback" and "Offensive line" are
    singular, "Receivers" and "Safeties" are plural -- and a note that says
    "CLE's quarterback are at 89.6%" reads as a mistake, because it is one.
    """
    head = label.strip().rstrip(".").split()[-1].lower() if label.strip() else ""
    return head.endswith("s") and not head.endswith("ss")


def verb(label: str, singular: str, plural_form: str) -> str:
    """The verb that agrees with a unit label: `verb(unit, "is", "are")`."""
    return plural_form if is_plural(label) else singular


def possessive(name: str) -> str:
    """"Delpit's". A name already ending in s takes the bare apostrophe."""
    cleaned = str(name).strip()
    if not cleaned:
        return ""
    return cleaned + ("'" if cleaned[-1].lower() == "s" else "'s")


def sentence(text: str) -> str:
    """Open on a capital, close on a full stop.

    Leaves an opening acronym alone: "EPA per play leads it" must not become
    "EPa per play leads it".
    """
    cleaned = " ".join(str(text).split())
    if not cleaned:
        return ""
    head = cleaned.split(" ", 1)[0].strip(".,;:")
    if not (len(head) > 1 and head.isupper()):
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned if cleaned[-1] in ".?!" else cleaned + "."


def lower_first(label: str) -> str:
    """A label as it reads mid-sentence, with an opening acronym preserved."""
    head = str(label).split(" ", 1)[0]
    if len(head) > 1 and head.isupper():
        return label
    return label[:1].lower() + label[1:]


def join_sentences(parts: Iterable[str]) -> str:
    """Several sentences into one paragraph."""
    return " ".join(sentence(p) for p in parts if str(p).strip())
