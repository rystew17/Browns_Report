"""Keys for the derived-file caches under data/derived.

A cache is only as good as its key. These add what a source file's hash
leaves out: which columns were read, and the code that built the rows.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path


def cache_key(columns, builder) -> str:
    """What a derived-file cache was built from besides its source file: the
    columns read and the code that turned them into rows.

    A cache keyed on its source alone keeps serving rows built by old code, or
    from a column list that has since grown -- the Guardians loader returned a
    frame silently missing ten seasons of a column that way.
    """
    digest = hashlib.sha256()
    digest.update(",".join(columns).encode())
    digest.update(inspect.getsource(builder).encode())
    return digest.hexdigest()[:16]


def stamp_matches(stamp: Path, key: dict) -> bool:
    try:
        recorded = json.loads(stamp.read_text())
    except (OSError, ValueError):
        return False
    return all(recorded.get(name) == value for name, value in key.items())
