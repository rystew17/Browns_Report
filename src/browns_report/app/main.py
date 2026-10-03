"""The web app: reports behind a token, a build button, and the scheduler's tick.

Adapted from guards-report, whose deployment taught most of what is written
in the comments below.

A build runs the CLI as a subprocess and relays its output as progress, so a
crash in a build cannot take the server down and the app stays decoupled from
the pipeline's internals.

On Cloud Run an instance lives only while a request is in flight. A build
started from a phone is kept alive by the phone's event stream; a scheduled
build is kept alive by `/api/tick` itself, which holds Cloud Scheduler's
request open until the build finishes rather than answering first.

Every run leaves its whole output behind twice: printed to Cloud Run's log as
it happens (which survives an instance killed mid-build) and saved as
`schedule/logs/<run>.log` in the bucket (which the page links to). On
2026-09-20 the closing build's traceback existed only in the instance's
memory, and was nearly lost with it.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import os
import re
import secrets
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from urllib.parse import unquote

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import (FileResponse, HTMLResponse, JSONResponse, PlainTextResponse,
                               StreamingResponse)

from browns_report.app import schedule
from browns_report.config import TEAM_ABBR, load_settings

app = FastAPI(title="Browns Report")
TOKEN_COOKIE = "browns_token"


@dataclass
class Job:
    """One run, and everything a browser needs to follow it."""

    id: str
    label: str
    status: str = "running"       # running | done | failed
    lines: list[str] = field(default_factory=list)
    output_path: str | None = None
    error: str | None = None
    failed_step: int | None = None     # index into the steps of the last attempt
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    # One queue per listener: a single shared queue split each line between
    # two watchers, and the one that missed the terminator waited forever.
    subscribers: list[asyncio.Queue] = field(default_factory=list)

    def publish(self, line: str) -> None:
        self.lines.append(line)
        for queue in list(self.subscribers):
            queue.put_nowait(line)


JOBS: dict[str, Job] = {}


def _settings():
    return load_settings()


RUN_ID = re.compile(r"^[0-9a-f]{12}$")
# A scheduled run tries its failed step once more if its slot is still open. A
# retry cures what goes away (a source timing out, an instance reclaimed), not a
# bug, which fails the same way twice; for that there is the log and a rebuild.
MAX_ATTEMPTS = 2


def log_path(data_dir: Path, run_id: str) -> Path:
    return schedule.log_path(data_dir).parent / "logs" / f"{run_id}.log"


def _save_log(job: Job) -> None:
    """The run's output so far, written whole: gcsfuse shows a file once closed."""
    try:
        path = log_path(_settings().data_dir, job.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(job.lines) + "\n", encoding="utf-8")
    except OSError as exc:            # a log that cannot be written must not fail the run
        print(f"[{job.id}] could not save the run log: {exc}", flush=True)


def _running() -> Job | None:
    return next((j for j in JOBS.values() if j.status == "running"), None)


async def _run_steps(job: Job, steps: list[list[str]]) -> None:
    """Run CLI commands in order, relaying output. A run that includes a build
    must end with a report written; a snapshot on its own writes none."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    for args in steps:
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "browns_report.cli", *args,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, env=env)
        assert process.stdout is not None
        async for raw in process.stdout:
            line = raw.decode("utf-8", errors="replace").rstrip()
            if not line:
                continue
            if line.endswith(".html"):
                job.output_path = line.strip()
            print(f"[{job.id}] {line}", flush=True)
            job.publish(line)
        await process.wait()
        _save_log(job)
        if process.returncode != 0:
            job.status = "failed"
            job.error = _why_it_died(process.returncode, args[0])
            job.failed_step = steps.index(args)
            print(f"[{job.id}] failed: {job.error}", flush=True)
            job.publish(f"__FAILED__ {job.error}")
            _save_log(job)
            return
    builds = any(args[0] in ("build", "slate") for args in steps)
    if job.output_path or not builds:
        job.status = "done"
        job.publish(f"__DONE__ {_relative_output(job.output_path)}")
    else:
        job.status = "failed"
        job.error = "finished without writing a report"
        job.publish(f"__FAILED__ {job.error}")


def _relative_output(path: str | None) -> str:
    """A finished build's report, named the way a URL names it.

    The file's own name is enough for a preview, which writes into the output
    directory itself. A slate writes `slate/2026-wk04/index.html`, and the
    basename alone sent the page to /report/index.html, which is nothing.
    """
    if not path:
        return ""
    where = Path(path)
    try:
        return where.resolve().relative_to(_settings().output_dir.resolve()).as_posix()
    except (ValueError, OSError):
        return where.name


def _why_it_died(returncode: int | None, step: str) -> str:
    """Name a failure the exit code alone knows. -9 on Cloud Run is almost
    always the memory limit or a reclaimed instance, and a bare code is
    unreadable from a phone."""
    if returncode == -9:
        return (f"{step} was killed (signal 9): the memory limit, or the instance was "
                f"reclaimed with nothing connected")
    if returncode == 2:
        return f"{step}: no Browns game found"
    return f"{step} exited with code {returncode}"


# ---------------------------------------------------------------------------
# Access
# ---------------------------------------------------------------------------
# Not authentication, and it does not pretend to be: a shared secret that keeps
# a leaked URL from becoming a public way to spend the shared odds quota.
# Unset, the app is open, which is what a laptop wants.
#
# A report is shared by a link of its own. Passing the access token to someone
# would also hand them the build button and the odds quota behind it, so a
# share link instead carries a signature of that one report's name: it opens
# that report and reaches nothing else, needs no account, and cannot be
# guessed from another report's link.


def share_signature(name: str, token: str) -> str:
    return hmac.new(token.encode(), f"report:{name}".encode(), hashlib.sha256).hexdigest()[:24]


def week_signature(week: str, token: str) -> str:
    return hmac.new(token.encode(), f"week:{week}".encode(), hashlib.sha256).hexdigest()[:24]


def week_of(name: str) -> str | None:
    """The slate week a page belongs to, as `slate/2026-wk04`, or None.

    A slate week is shared whole rather than page by page. Sharing one game
    and nothing else would be useless: its first link is back to the index,
    and the index's links are to the other games.
    """
    parts = PurePosixPath(name.replace("\\", "/")).parts
    if len(parts) >= 3 and parts[0] == "slate":
        return f"{parts[0]}/{parts[1]}"
    return None


def share_path(name: str, token: str) -> str:
    week = week_of(name)
    if week is not None:
        return f"/share/{name}?s={week_signature(week, token)}"
    return f"/share/{name}?s={share_signature(name, token)}"


def week_cookie(week: str) -> str:
    """One cookie per shared week, scoped to that week's path.

    The pages link to each other with relative hrefs, which carry no query
    string, so the signature has to survive the first click. Scoping the
    cookie to `/share/slate/<week>/` is what keeps it from being a key to
    anything else.
    """
    return "slate_" + week.replace("/", "_").replace("-", "_")


def _shared(request: Request, expected: str) -> str | None:
    """The share grant this request carries, or None.

    Returns the empty string for a single report and the week's name for a
    slate week, so the caller knows which cookie to set.
    """
    prefix = "/share/"
    if request.method != "GET" or not request.url.path.startswith(prefix):
        return None
    name = unquote(request.url.path[len(prefix):])
    if not name:
        return None
    supplied = request.query_params.get("s", "")
    week = week_of(name)
    if week is not None:
        if secrets.compare_digest(supplied, week_signature(week, expected)):
            return week
        held = request.cookies.get(week_cookie(week), "")
        if secrets.compare_digest(held, week_signature(week, expected)):
            return week
        return None
    return "" if secrets.compare_digest(supplied, share_signature(name, expected)) else None


@app.middleware("http")
async def _require_token(request: Request, call_next):
    expected = _settings().access_token
    if not expected:
        return await call_next(request)
    grant = _shared(request, expected)
    if grant is not None:
        response = await call_next(request)
        if grant:
            response.set_cookie(week_cookie(grant), week_signature(grant, expected),
                                max_age=60 * 60 * 24 * 14, httponly=True, samesite="lax",
                                path=f"/share/{grant}/",
                                secure=request.url.scheme == "https")
        return response
    supplied = (request.query_params.get("k") or request.headers.get("x-access-token", "")
                or request.cookies.get(TOKEN_COOKIE, ""))
    if not secrets.compare_digest(supplied, expected):
        return JSONResponse({"detail": "Not found"}, status_code=404)
    response = await call_next(request)
    if request.query_params.get("k") == expected:
        response.set_cookie(TOKEN_COOKIE, expected, max_age=60 * 60 * 24 * 365,
                            httponly=True, samesite="lax", secure=request.url.scheme == "https")
    return response


# ---------------------------------------------------------------------------
# Builds
# ---------------------------------------------------------------------------


@app.post("/api/generate")
async def generate() -> JSONResponse:
    """A live build of the next game's report, started from the page."""
    running = _running()
    if running:
        # Two builds in one container both die on the memory limit.
        return JSONResponse({"ok": False, "error": "a build is already running",
                             "job_id": running.id}, status_code=409)
    job = Job(id=uuid.uuid4().hex[:12], label="build")
    JOBS[job.id] = job
    asyncio.create_task(_run_steps(job, [["build", "--date", "today"]]))
    return JSONResponse({"job_id": job.id})


@app.post("/api/slate")
async def generate_slate() -> JSONResponse:
    """A live build of the whole week's slate, started from the page."""
    running = _running()
    if running:
        return JSONResponse({"ok": False, "error": "a build is already running",
                             "job_id": running.id}, status_code=409)
    job = Job(id=uuid.uuid4().hex[:12], label="slate")
    JOBS[job.id] = job
    asyncio.create_task(_run_steps(job, [["slate"]]))
    return JSONResponse({"job_id": job.id})


def _next_game():
    from browns_report.cli import _parse_date
    from browns_report.ingest import boundaries
    from browns_report.ingest.corpus import Corpus
    from browns_report.ingest.game import find_game

    settings = _settings()
    corpus = Corpus(settings.data_dir / "corpus")
    frame = boundaries.with_kickoffs(corpus.read("schedules"))
    return find_game(frame, team=TEAM_ABBR, on=_parse_date("today"))


STEPS = {
    schedule.EVENING: [["build", "--date", "today"]],
    # The snapshot first: seconds, where the build takes minutes.
    schedule.CLOSE: [["props", "--date", "today"], ["build", "--date", "today"]],
    schedule.SLATE_THURSDAY: [["slate"]],
    schedule.SLATE_SUNDAY: [["slate"]],
}
SLATE_SLOTS = (schedule.SLATE_THURSDAY, schedule.SLATE_SUNDAY)


def _next_slate():
    """The week the slate would build now, when it opened, and what is left.

    Two kickoffs, for two jobs: the week's first game anchors its Thursday and
    Sunday slots, and the first game still to be played is what a slot shuts
    before.
    """
    import pandas as pd

    from browns_report.ingest import boundaries
    from browns_report.ingest.corpus import Corpus
    from browns_report.slate import select

    settings = _settings()
    corpus = Corpus(settings.data_dir / "corpus")
    frame = boundaries.with_kickoffs(corpus.read("schedules"))
    now = datetime.now(timezone.utc)
    week = select.find_slate(frame, as_of=now)

    def earliest(frame_):
        if frame_.empty:
            return None
        stamps = pd.to_datetime(frame_["kickoff_utc"], utc=True).dropna()
        return stamps.min().to_pydatetime() if len(stamps) else None

    return week, earliest(week.games), earliest(week.to_project)


@app.post("/api/tick")
async def tick() -> JSONResponse:
    """Cloud Scheduler calls this every 15 minutes. Usually it does nothing.

    When a slot is due it runs it and holds this request open until the run
    ends: the request in flight is what keeps the instance, and the build in
    it, alive.
    """
    settings = _settings()
    now = datetime.now(timezone.utc)
    runs = schedule.runs(settings.data_dir)

    # The preview's slots first: they are tied to one kickoff and cannot wait,
    # where a slate slot has a twelve-hour window to be run in.
    subject, slot, week_opens, next_kickoff = None, None, None, None
    try:
        game = await asyncio.to_thread(_next_game)
    except LookupError as exc:
        game, reason = None, str(exc)
    else:
        reason = None
        if game.kickoff_utc is None:
            game, reason = None, "no kickoff time yet"
    if game is not None:
        subject = game.game_id
        slot = schedule.due(now, game_id=game.game_id, kickoff=game.kickoff_utc, runs=runs)

    if slot is None:
        try:
            week, week_opens, next_kickoff = await asyncio.to_thread(_next_slate)
        # Broad on purpose: this runs unattended every fifteen minutes, and a
        # corpus file that will not read is a reason to do nothing, not to
        # answer the scheduler with a 500.
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"ran": None, "game": subject,
                                 "reason": reason or str(exc)})
        key = schedule.slate_key(week.season, week.week)
        if week_opens is None:
            return JSONResponse({"ran": None, "game": subject, "week": key,
                                 "reason": "the week has no kickoff time yet"})
        slot = schedule.slate_due(now, key=key, week_opens=week_opens,
                                  next_kickoff=next_kickoff, runs=runs)
        if slot is None:
            return JSONResponse({"ran": None, "game": subject, "week": key,
                                 "reason": reason})
        subject = key
    steps = STEPS[slot]
    if _running():
        if slot != schedule.CLOSE:
            return JSONResponse({"ran": None, "reason": "a build is already running"})
        # The closing snapshot cannot wait for a build someone started by hand:
        # the window shuts at kickoff. It is seconds of work and light on
        # memory, so it runs alongside; the report that build writes stands in
        # for this slot's.
        steps = STEPS[slot][:1]

    run_id = uuid.uuid4().hex[:12]
    schedule.record(settings.data_dir, {"run_id": run_id, "game_id": subject,
                                        "slot": slot, "status": "started",
                                        "started_at": now.isoformat()})
    job = Job(id=run_id, label=f"{slot} slot")
    JOBS[job.id] = job
    windows = (schedule.slate_slots(week_opens, next_kickoff) if slot in SLATE_SLOTS
               else schedule.slots(game.kickoff_utc))
    shuts = next(s.shuts for s in windows if s.name == slot)
    attempts = 0
    remaining = steps
    while True:
        attempts += 1
        await _run_steps(job, remaining)
        if (job.status == "done" or job.failed_step is None or attempts >= MAX_ATTEMPTS
                or datetime.now(timezone.utc) >= shuts):
            break
        remaining = remaining[job.failed_step:]
        job.status, job.error, job.failed_step = "running", None, None
        job.publish(f"retrying {remaining[0][0]} (attempt {attempts + 1}) ...")
    schedule.record(settings.data_dir, {
        "run_id": run_id, "status": "done" if job.status == "done" else "failed",
        "finished_at": datetime.now(timezone.utc).isoformat(), "error": job.error,
        "attempts": attempts, "log": log_path(settings.data_dir, run_id).name,
        "report": _relative_output(job.output_path) or None})
    return JSONResponse({"ran": slot, "game": subject, "status": job.status,
                         "error": job.error})


def _game_by_id(game_id: str):
    from browns_report.ingest import boundaries
    from browns_report.ingest.corpus import Corpus

    settings = _settings()
    frame = boundaries.with_kickoffs(Corpus(settings.data_dir / "corpus").read("schedules"))
    rows = frame[frame["game_id"] == game_id]
    if rows.empty:
        raise LookupError(f"{game_id} is not on the schedule")
    return SimpleNamespace(game_id=game_id, kickoff_utc=rows["kickoff_utc"].iloc[0])


def rebuild_as_of(slot: str, kickoff: datetime) -> datetime:
    """The instant a failed slot's report is rebuilt as of: its slot's close, so
    the rebuild reads the snapshots the slot took and nothing later."""
    return next(s.shuts for s in schedule.slots(kickoff) if s.name == slot)


@app.post("/api/rebuild/{run_id}")
async def rebuild(run_id: str) -> JSONResponse:
    """Rebuild a failed slot's report as of the slot's close.

    What the slot paid for -- its props snapshot -- is kept, so a rebuild spends
    nothing: it reads that snapshot and writes the report the slot should have.
    A rebuild is not live, so it has no kickoff forecast and takes the typical
    wind, as any rebuild of a past date does.
    """
    settings = _settings()
    if not RUN_ID.match(run_id):
        raise HTTPException(status_code=404, detail="unknown run")
    runs = schedule.runs(settings.data_dir)
    failed = next((r for r in runs if r["run_id"] == run_id), None)
    if failed is None or failed.get("status") != "failed":
        return JSONResponse({"ok": False, "error": "only a failed run can be rebuilt"},
                            status_code=409)
    if any(r.get("game_id") == failed["game_id"] and r.get("slot") == failed["slot"]
           and r.get("status") == "done" for r in runs):
        return JSONResponse({"ok": False, "error": "this slot already has a report"},
                            status_code=409)
    running = _running()
    if running:
        return JSONResponse({"ok": False, "error": "a build is already running",
                             "job_id": running.id}, status_code=409)
    try:
        game = await asyncio.to_thread(_game_by_id, failed["game_id"])
    except LookupError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
    as_of = rebuild_as_of(failed["slot"], game.kickoff_utc)
    new_id = uuid.uuid4().hex[:12]
    schedule.record(settings.data_dir, {"run_id": new_id, "game_id": failed["game_id"],
                                        "slot": failed["slot"], "status": "started",
                                        "rebuild_of": run_id,
                                        "started_at": datetime.now(timezone.utc).isoformat()})
    job = Job(id=new_id, label=f"rebuild of the {failed['slot']} slot")
    JOBS[job.id] = job

    async def run() -> None:
        await _run_steps(job, [["build", "--game-id", failed["game_id"],
                                "--as-of", as_of.isoformat()]])
        schedule.record(settings.data_dir, {
            "run_id": new_id, "status": "done" if job.status == "done" else "failed",
            "finished_at": datetime.now(timezone.utc).isoformat(), "error": job.error,
            "attempts": 1, "log": log_path(settings.data_dir, new_id).name,
            "report": Path(job.output_path).name if job.output_path else None})

    asyncio.create_task(run())
    return JSONResponse({"job_id": new_id, "as_of": as_of.isoformat()})


@app.get("/api/log/{run_id}")
async def run_log(run_id: str) -> PlainTextResponse:
    if not RUN_ID.match(run_id):
        raise HTTPException(status_code=404, detail="unknown run")
    path = log_path(_settings().data_dir, run_id)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="no log for that run")
    return PlainTextResponse(path.read_text(encoding="utf-8"),
                             headers={"Cache-Control": "no-cache"})


@app.get("/api/events/{job_id}")
async def events(job_id: str) -> StreamingResponse:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown job")

    async def stream():
        queue: asyncio.Queue = asyncio.Queue()
        job.subscribers.append(queue)
        try:
            for line in list(job.lines):
                yield f"data: {line}\n\n"
            if job.status != "running":
                marker = "__DONE__" if job.status == "done" else "__FAILED__"
                name = _relative_output(job.output_path) or (job.error or "")
                yield f"data: {marker} {name}\n\n"
                return
            while True:
                try:
                    line = await asyncio.wait_for(queue.get(), timeout=30)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                yield f"data: {line}\n\n"
                if line.startswith(("__DONE__", "__FAILED__")):
                    return
        finally:
            if queue in job.subscribers:
                job.subscribers.remove(queue)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ---------------------------------------------------------------------------
# Reports and status
# ---------------------------------------------------------------------------


@app.get("/api/reports")
async def reports() -> JSONResponse:
    from browns_report.report import format as fmt

    out = _settings().output_dir
    if not out.exists():
        return JSONResponse([])
    items = []
    for path in sorted(out.glob("*.html"), reverse=True):
        stat = path.stat()
        items.append({"name": path.name, "kind": "preview",
                      "label": path.name, "size_kb": round(stat.st_size / 1024),
                      "modified": fmt.stamp(datetime.fromtimestamp(stat.st_mtime,
                                                                   tz=timezone.utc))})
    # A slate week is one entry, its index, with the games counted: fifteen
    # rows of pages nobody opens from here would bury the preview's reports.
    for index in sorted(out.glob("slate/*/index.html"), reverse=True):
        week = index.parent
        pages = [p for p in week.glob("*.html") if p.name != "index.html"]
        stat = index.stat()
        items.append({
            "name": f"slate/{week.name}/index.html", "kind": "slate",
            "label": f"Week {week.name} slate",
            "games": len(pages),
            "size_kb": round(sum(p.stat().st_size for p in [index, *pages]) / 1024),
            "modified": fmt.stamp(datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc))})
    return JSONResponse(items)


def unrecovered(runs: list[dict]) -> list[dict]:
    """Failed slots, of any game, that still have no report: the ones a rebuild
    is for. The status's slot table shows only the next game, and on game day
    the next game becomes the following week's the moment this one kicks off."""
    done = {(r.get("game_id"), r.get("slot")) for r in runs if r.get("status") == "done"}
    latest: dict[tuple, dict] = {}
    for r in runs:
        if r.get("status") == "failed" and (r.get("game_id"), r.get("slot")) not in done:
            latest[(r.get("game_id"), r.get("slot"))] = r
    return [{"run_id": r["run_id"], "game_id": r["game_id"], "slot": r["slot"],
             "error": r.get("error"), "log": bool(r.get("log"))} for r in latest.values()]


def _slate_status(settings, now: datetime) -> dict | None:
    """The week the slate covers, its two slots, and what has run for them.

    Cleveland's own game can be a bye or out of the eight-day window while the
    league plays on, so this is read on its own and the page shows it whether
    or not there is a preview to show beside it.
    """
    from browns_report.report import format as fmt

    try:
        week, week_opens, next_kickoff = _next_slate()
    except Exception as exc:  # noqa: BLE001 -- the page says why, and the rest of it still loads
        return {"week": None, "reason": f"{type(exc).__name__}: {exc}"}
    key = schedule.slate_key(week.season, week.week)
    runs = [r for r in schedule.runs(settings.data_dir) if r.get("game_id") == key]
    return {
        "week": f"{week.season} week {week.week}", "key": key,
        "games": len(week.to_project), "played": len(week.finished_ids),
        "first_kickoff": fmt.kickoff_et(next_kickoff) if next_kickoff else None,
        "index": f"slate/{week.season}-wk{week.week:02d}/index.html",
        "slots": [{"name": s.name, "opens": fmt.kickoff_et(s.opens),
                   "shuts": fmt.kickoff_et(s.shuts), "open_now": s.holds(now),
                   "runs": [{"status": r.get("status"), "run_id": r.get("run_id"),
                             "error": r.get("error"), "log": bool(r.get("log"))}
                            for r in runs if r.get("slot") == s.name]}
                  for s in (schedule.slate_slots(week_opens, next_kickoff)
                            if week_opens else [])],
    }


@app.get("/api/status")
async def status() -> JSONResponse:
    """The next game, its two slots, what has run, and the credit budget."""
    from browns_report.odds import budget, store
    from browns_report.report import format as fmt

    settings = _settings()
    now = datetime.now(timezone.utc)
    body: dict = {"running": None}
    running = _running()
    if running:
        body["running"] = {"job_id": running.id, "label": running.label}
    body["slate"] = await asyncio.to_thread(_slate_status, settings, now)
    try:
        game = await asyncio.to_thread(_next_game)
    except LookupError as exc:
        body["game"] = None
        body["reason"] = str(exc)
        body["unrecovered"] = unrecovered(schedule.runs(settings.data_dir))
        return JSONResponse(body)
    body["game"] = {"id": game.game_id, "label": game.label, "week": game.week,
                    "kickoff": fmt.kickoff_et(game.kickoff_utc)}
    if game.kickoff_utc is not None:
        runs = [r for r in schedule.runs(settings.data_dir) if r.get("game_id") == game.game_id]
        body["slots"] = [{"name": s.name, "opens": fmt.kickoff_et(s.opens),
                          "shuts": fmt.kickoff_et(s.shuts), "open_now": s.holds(now),
                          "runs": [{"status": r.get("status"),
                                    "started": (fmt.kickoff_et(datetime.fromisoformat(r["started_at"]))
                                                if r.get("started_at") else ""),
                                    "report": r.get("report"), "error": r.get("error"),
                                    "run_id": r.get("run_id"), "attempts": r.get("attempts"),
                                    "log": bool(r.get("log")), "rebuild_of": r.get("rebuild_of")}
                                   for r in runs if r.get("slot") == s.name]}
                         for s in schedule.slots(game.kickoff_utc)]
    body["unrecovered"] = unrecovered(schedule.runs(settings.data_dir))
    pulls = store.pull_records(settings.data_dir)
    body["credits"] = {"month_spent": budget.month_spend(pulls, now), "cap": budget.MONTHLY_CAP,
                       "reserve": budget.RESERVE_CREDITS,
                       "remaining": (int(pulls[-1]["credits_remaining"]) if pulls
                                     and pulls[-1].get("credits_remaining") is not None else None)}
    return JSONResponse(body)


def _safe_report(name: str) -> Path:
    """A report name from the URL, confined to the output directory."""
    out = _settings().output_dir.resolve()
    path = (out / name).resolve()
    if not path.is_relative_to(out) or path.suffix != ".html" or not path.is_file():
        raise HTTPException(status_code=404, detail="report not found")
    return path


@app.get("/report/{name:path}")
async def view_report(name: str) -> FileResponse:
    return FileResponse(_safe_report(name), media_type="text/html",
                        headers={"Cache-Control": "no-cache"})


@app.get("/share/{name:path}")
async def shared_report(name: str) -> FileResponse:
    """One report, read-only, for someone holding its share link.

    The token middleware lets this through only when the signature matches the
    report in the path, so a share link opens that report and nothing else:
    no other report, no build, no API, no run log.
    """
    return FileResponse(_safe_report(name), media_type="text/html",
                        headers={"Cache-Control": "no-cache"})


@app.get("/api/share/{name:path}")
async def share_link(name: str, request: Request) -> JSONResponse:
    """The link to hand to somebody else, for the page's copy button."""
    report = _safe_report(name)
    # The path under the output directory, not the bare filename: a slate page
    # is `slate/2026-wk04/index.html`, and its own name alone names nothing.
    relative = report.relative_to(_settings().output_dir.resolve()).as_posix()
    token = _settings().access_token
    # Cloud Run ends TLS in front of the app, so the app sees http and a link
    # built from what it sees costs the person a redirect.
    scheme = request.headers.get("x-forwarded-proto", request.url.scheme)
    base = str(request.base_url)[:-1].replace("http://", f"{scheme}://", 1)
    if not token:
        # With no token the whole app is open, so its ordinary link is the link.
        return JSONResponse({"url": f"{base}/report/{relative}"})
    return JSONResponse({"url": base + share_path(relative, token)})


@app.get("/download/{name:path}")
async def download_report(name: str) -> FileResponse:
    path = _safe_report(name)
    return FileResponse(path, media_type="text/html", filename=path.name)


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse((Path(__file__).parent / "index.html").read_text(encoding="utf-8"))


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Run the app. Cloud Run assigns PORT and needs every interface."""
    import uvicorn

    port = int(os.environ.get("PORT", port))
    if os.environ.get("PORT"):
        host = "0.0.0.0"  # noqa: S104 -- required by the runtime
    print(f"Browns Report running at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="warning")
