"""When the deployed app builds on its own. Pure decisions plus a small run log.

Two slots per game, chosen by the user on 2026-09-16:

* **Evening** -- Friday evening before the game, from 19:00 Eastern. A game on
  Tuesday through Friday has no Friday evening in its week, so it takes the
  evening before kickoff instead. The slot stays open until two hours before
  kickoff, so a missed tick (a deploy, an outage) catches up on Saturday
  rather than skipping the week.
* **Close** -- 25 to 5 minutes before kickoff. The props snapshot is taken
  first and the report built after, so a slow build cannot push the snapshot
  past kickoff. Cloud Scheduler ticks every 15 minutes, and a 20-minute slot
  always holds at least one tick.

Nothing else runs on a schedule. Each slot runs once per game: a tick records
the run when it starts, and a later tick sees it. A run that started and never
finished is retried after `STALE_AFTER`, because a killed container leaves no
"failed" behind to read.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

EASTERN = ZoneInfo("America/New_York")
EVENING_START = time(19, 0)
EVENING_ENDS_BEFORE_KICKOFF = timedelta(hours=2)
CLOSE_OPENS = timedelta(minutes=25)
CLOSE_SHUTS = timedelta(minutes=5)
STALE_AFTER = timedelta(minutes=45)

EVENING = "evening"
CLOSE = "close"
# Weekdays (Monday is 0) whose kickoff has no Friday evening before it that week.
EVE_OF_GAME_DAYS = {1, 2, 3, 4}


@dataclass(frozen=True)
class Slot:
    name: str
    opens: datetime
    shuts: datetime

    def holds(self, now: datetime) -> bool:
        return self.opens <= now < self.shuts


def slots(kickoff: datetime) -> tuple[Slot, Slot]:
    local = kickoff.astimezone(EASTERN)
    if local.weekday() in EVE_OF_GAME_DAYS:
        evening_day = local.date() - timedelta(days=1)
    else:
        # Saturday (5), Sunday (6) and Monday (0) all look back to Friday.
        evening_day = local.date() - timedelta(days=(local.weekday() - 4) % 7)
    opens = datetime.combine(evening_day, EVENING_START, tzinfo=EASTERN)
    evening = Slot(EVENING, opens.astimezone(timezone.utc),
                   kickoff - EVENING_ENDS_BEFORE_KICKOFF)
    close = Slot(CLOSE, kickoff - CLOSE_OPENS, kickoff - CLOSE_SHUTS)
    return evening, close


def due(now: datetime, *, game_id: str, kickoff: datetime, runs: list[dict]) -> str | None:
    """The slot to run for this game now, or None."""
    for slot in slots(kickoff):
        if not slot.holds(now):
            continue
        mine = [r for r in runs if r["game_id"] == game_id and r["slot"] == slot.name]
        if any(r["status"] == "done" for r in mine):
            return None
        if any(r["status"] == "started" and now - _when(r["started_at"]) < STALE_AFTER
               for r in mine):
            return None
        return slot.name
    return None


def _when(value) -> datetime:
    return value if isinstance(value, datetime) else datetime.fromisoformat(value)


# ---------------------------------------------------------------------------
# The run log: one JSON line per event, in the data directory -- which on
# Cloud Run is the mounted bucket, so it outlives the container.
# ---------------------------------------------------------------------------

def log_path(data_dir: Path) -> Path:
    return Path(data_dir) / "schedule" / "runs.jsonl"


def runs(data_dir: Path) -> list[dict]:
    """The latest state of each run, oldest first."""
    path = log_path(data_dir)
    if not path.is_file():
        return []
    latest: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            latest[entry["run_id"]] = {**latest.get(entry["run_id"], {}), **entry}
    return list(latest.values())


def record(data_dir: Path, entry: dict) -> None:
    path = log_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, default=str) + "\n")
