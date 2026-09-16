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
"""

from __future__ import annotations

import asyncio
import os
import secrets
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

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
            job.publish(line)
        await process.wait()
        if process.returncode != 0:
            job.status = "failed"
            job.error = _why_it_died(process.returncode, args[0])
            job.publish(f"__FAILED__ {job.error}")
            return
    builds = any(args[0] == "build" for args in steps)
    if job.output_path or not builds:
        job.status = "done"
        job.publish(f"__DONE__ {Path(job.output_path).name if job.output_path else ''}")
    else:
        job.status = "failed"
        job.error = "finished without writing a report"
        job.publish(f"__FAILED__ {job.error}")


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


@app.middleware("http")
async def _require_token(request: Request, call_next):
    expected = _settings().access_token
    if not expected:
        return await call_next(request)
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
}


@app.post("/api/tick")
async def tick() -> JSONResponse:
    """Cloud Scheduler calls this every 15 minutes. Usually it does nothing.

    When a slot is due it runs it and holds this request open until the run
    ends: the request in flight is what keeps the instance, and the build in
    it, alive.
    """
    settings = _settings()
    now = datetime.now(timezone.utc)
    try:
        game = await asyncio.to_thread(_next_game)
    except LookupError as exc:
        return JSONResponse({"ran": None, "reason": str(exc)})
    if game.kickoff_utc is None:
        return JSONResponse({"ran": None, "reason": "no kickoff time yet"})
    slot = schedule.due(now, game_id=game.game_id, kickoff=game.kickoff_utc,
                        runs=schedule.runs(settings.data_dir))
    if slot is None:
        return JSONResponse({"ran": None, "game": game.game_id})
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
    schedule.record(settings.data_dir, {"run_id": run_id, "game_id": game.game_id,
                                        "slot": slot, "status": "started",
                                        "started_at": now.isoformat()})
    job = Job(id=run_id, label=f"{slot} slot")
    JOBS[job.id] = job
    await _run_steps(job, steps)
    schedule.record(settings.data_dir, {
        "run_id": run_id, "status": "done" if job.status == "done" else "failed",
        "finished_at": datetime.now(timezone.utc).isoformat(), "error": job.error,
        "report": Path(job.output_path).name if job.output_path else None})
    return JSONResponse({"ran": slot, "game": game.game_id, "status": job.status,
                         "error": job.error})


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
                name = Path(job.output_path).name if job.output_path else (job.error or "")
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
        items.append({"name": path.name, "size_kb": round(stat.st_size / 1024),
                      "modified": fmt.stamp(datetime.fromtimestamp(stat.st_mtime,
                                                                   tz=timezone.utc))})
    return JSONResponse(items)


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
    try:
        game = await asyncio.to_thread(_next_game)
    except LookupError as exc:
        body["game"] = None
        body["reason"] = str(exc)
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
                                    "report": r.get("report"), "error": r.get("error")}
                                   for r in runs if r.get("slot") == s.name]}
                         for s in schedule.slots(game.kickoff_utc)]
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


@app.get("/report/{name}")
async def view_report(name: str) -> FileResponse:
    return FileResponse(_safe_report(name), media_type="text/html",
                        headers={"Cache-Control": "no-cache"})


@app.get("/download/{name}")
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
