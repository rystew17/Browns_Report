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
    return _due(now, slots(kickoff), key=game_id, runs=runs)


def _due(now: datetime, candidates, *, key: str, runs: list[dict]) -> str | None:
    for slot in candidates:
        if not slot.holds(now):
            continue
        mine = [r for r in runs if r.get("game_id") == key and r.get("slot") == slot.name]
        if any(r["status"] == "done" for r in mine):
            return None
        if any(r["status"] == "started" and now - _when(r["started_at"]) < STALE_AFTER
               for r in mine):
            return None
        return slot.name
    return None


# ---------------------------------------------------------------------------
# The slate report's own slots
#
# A Sunday morning build and a Thursday one, as the owner asked. They are not
# tied to one kickoff the way the preview's slots are, because the slate
# covers a whole week; they are calendar slots that shut before the first game
# they would otherwise describe in the future tense while it is being played.
# Each runs once a week, through the same run log and the same staleness rule.
# ---------------------------------------------------------------------------

SLATE_THURSDAY = "slate-thursday"
SLATE_SUNDAY = "slate-sunday"
SLATE_STARTS = ((SLATE_THURSDAY, time(17, 0), 3), (SLATE_SUNDAY, time(8, 0), 6))
# Long enough to catch up after an outage, and no longer: a slot that outlived
# its week would rebuild it on the following Wednesday.
SLATE_WINDOW = timedelta(hours=12)
# A build takes about two minutes; this keeps the published week clear of the
# first kickoff it still projects.
SLATE_SHUTS_BEFORE = timedelta(minutes=20)


def slate_slots(week_opens: datetime, next_kickoff: datetime | None = None) -> tuple[Slot, ...]:
    """The slate slots of the week whose first game kicks off at `week_opens`.

    Anchored to the week being built, not to the clock. A week is named by its
    Sunday: the first Sunday on or after its first kickoff, with Thursday
    three days before it. Anchoring on "the most recent Thursday and Sunday
    before now" instead put a Friday build's Sunday slot on the Sunday just
    gone, which belongs to the week before.

    `next_kickoff` is the first game the slate still has to project, which is
    what a slot shuts before. A week with none left is one the slate declines
    to build anyway.
    """
    local = week_opens.astimezone(EASTERN)
    sunday = local.date() + timedelta(days=(6 - local.weekday()) % 7)
    days = {SLATE_SUNDAY: sunday, SLATE_THURSDAY: sunday - timedelta(days=3)}
    out = []
    for name, start, _weekday in SLATE_STARTS:
        opens = datetime.combine(days[name], start, tzinfo=EASTERN).astimezone(timezone.utc)
        shuts = opens + SLATE_WINDOW
        if next_kickoff is not None:
            shuts = min(shuts, next_kickoff - SLATE_SHUTS_BEFORE)
        if shuts > opens:
            out.append(Slot(name, opens, shuts))
    return tuple(out)


def slate_key(season: int, week: int) -> str:
    """What the run log calls a week, where a preview's row names a game."""
    return f"slate:{season}-wk{week:02d}"


def slate_due(now: datetime, *, key: str, week_opens: datetime,
              next_kickoff: datetime | None, runs: list[dict]) -> str | None:
    """The slate slot to run now, or None."""
    return _due(now, slate_slots(week_opens, next_kickoff), key=key, runs=runs)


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
