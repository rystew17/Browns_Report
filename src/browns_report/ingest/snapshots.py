"""Snapshots of sources that change and forget.

The injury report and the live depth chart are overwritten in place: by
Friday, Wednesday's version is gone, and nobody publishes the history. So we
keep our own. Each snapshot is one JSON file:

    data/snapshots/{kind}/{season}/{YYYY-MM-DDTHH-MM-SSZ}_{key}.json

holding the parsed rows *and* the provenance of the payload they came from
(URL, fetch time, sha256, archive path). The raw page itself is in the
archive, so a snapshot can always be re-parsed from what was actually served.

Kinds:

* `club_injuries` -- a club site's report, both clubs in its matchup.
* `nfl_injuries` -- NFL.com's league-wide report.
* `espn_depth` -- ESPN's live depth chart for one team.
* `espn_injuries` -- ESPN's current injury notes for both clubs in the game.
  Official reports only exist during the practice week and only cover this
  week's game; ESPN carries statuses (including injured reserve) the rest of
  the time, and a rebuilt report needs what was known then, not now.

A report reads the latest snapshot at or before its cutoff, so a rebuild of
an old report reads what was known then.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from browns_report.sources.http import FetchResult

KINDS = ("club_injuries", "nfl_injuries", "espn_depth", "espn_injuries")
_STAMP = "%Y-%m-%dT%H-%M-%SZ"


@dataclass(frozen=True)
class Snapshot:
    kind: str
    key: str
    season: int
    taken_at: datetime
    provenance: list[dict[str, Any]]
    payload: Any
    path: Path


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    return value


def save(
    root: Path,
    *,
    kind: str,
    key: str,
    season: int,
    payload: Any,
    sources: list[FetchResult],
    taken_at: datetime | None = None,
) -> Path:
    if kind not in KINDS:
        raise ValueError(f"unknown snapshot kind {kind!r}")
    taken = (taken_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    path = root / kind / str(season) / f"{taken.strftime(_STAMP)}_{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "kind": kind,
        "key": key,
        "season": season,
        "taken_at": taken.isoformat(),
        "provenance": [s.provenance() for s in sources],
        "payload": _jsonable(payload),
    }
    tmp = path.with_suffix(".json.partial")
    tmp.write_text(json.dumps(document, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return path


def _load(path: Path) -> Snapshot:
    doc = json.loads(path.read_text(encoding="utf-8"))
    return Snapshot(
        kind=doc["kind"], key=doc["key"], season=doc["season"],
        taken_at=datetime.fromisoformat(doc["taken_at"]),
        provenance=doc["provenance"], payload=doc["payload"], path=path,
    )


def history(root: Path, *, kind: str, key: str, season: int) -> list[Snapshot]:
    """Every snapshot for one kind and key, oldest first."""
    folder = root / kind / str(season)
    if not folder.exists():
        return []
    paths = sorted(folder.glob(f"*_{key}.json"))
    return [_load(p) for p in paths]


def latest(root: Path, *, kind: str, key: str, season: int,
           as_of: datetime) -> Snapshot | None:
    """The newest snapshot taken at or before `as_of`, or None."""
    eligible = [s for s in history(root, kind=kind, key=key, season=season)
                if s.taken_at <= as_of]
    return eligible[-1] if eligible else None
