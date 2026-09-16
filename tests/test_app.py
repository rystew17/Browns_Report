"""The web app and its schedule, offline.

The schedule is the part that spends credits unattended, so its rules are
pinned against real kickoff shapes: a Sunday afternoon, Thursday and Monday
nights, a Saturday. The app's token and its tick are tested through FastAPI's
client with the builds replaced, so nothing here runs a build or calls an API.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from browns_report.app import main, schedule

ET = ZoneInfo("America/New_York")


def _et(*args):
    return datetime(*args, tzinfo=ET).astimezone(timezone.utc)


# ---------------------------------------------------------------------------
# Slots
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kickoff, evening_opens", [
    (_et(2026, 9, 20, 13, 0), _et(2026, 9, 18, 19, 0)),    # Sunday: Friday before
    (_et(2026, 10, 1, 20, 15), _et(2026, 9, 30, 19, 0)),   # Thursday: the evening before
    (_et(2026, 10, 12, 20, 15), _et(2026, 10, 9, 19, 0)),  # Monday: Friday before
    (_et(2026, 12, 19, 16, 30), _et(2026, 12, 18, 19, 0)), # Saturday: Friday before
    (_et(2026, 11, 27, 15, 0), _et(2026, 11, 26, 19, 0)),  # Friday game: Thursday evening
])
def test_the_evening_slot_opens_the_evening_that_belongs_to_the_game(kickoff, evening_opens):
    evening, close = schedule.slots(kickoff)
    assert evening.opens == evening_opens
    assert evening.shuts == kickoff - timedelta(hours=2)
    assert close.opens == kickoff - timedelta(minutes=25)
    assert close.shuts == kickoff - timedelta(minutes=5)


def test_a_fifteen_minute_tick_always_lands_in_the_closing_slot():
    for minute in range(0, 60):
        kickoff = _et(2026, 9, 20, 13, 0) + timedelta(minutes=minute)
        _, close = schedule.slots(kickoff)
        ticks = [close.opens.replace(minute=m, second=0, microsecond=0)
                 for m in (0, 15, 30, 45)] + [
                    (close.opens + timedelta(hours=1)).replace(minute=m, second=0, microsecond=0)
                    for m in (0, 15, 30, 45)]
        assert any(close.holds(t) for t in ticks), kickoff


def test_each_slot_runs_once_and_a_dead_run_is_retried():
    kickoff = _et(2026, 9, 20, 13, 0)
    friday = _et(2026, 9, 18, 19, 15)
    game = dict(game_id="g", kickoff=kickoff)
    assert schedule.due(friday, runs=[], **game) == "evening"
    assert schedule.due(_et(2026, 9, 18, 18, 45), runs=[], **game) is None
    assert schedule.due(_et(2026, 9, 17, 19, 15), runs=[], **game) is None
    started = {"game_id": "g", "slot": "evening", "status": "started",
               "started_at": friday.isoformat()}
    assert schedule.due(friday + timedelta(minutes=15), runs=[started], **game) is None
    # A container killed mid-build leaves only "started"; after 45 minutes it is retried.
    assert schedule.due(friday + timedelta(hours=1), runs=[started], **game) == "evening"
    done = {**started, "status": "done"}
    assert schedule.due(friday + timedelta(hours=1), runs=[done], **game) is None
    # Missed on Friday, caught up on Saturday; closed two hours before kickoff.
    assert schedule.due(_et(2026, 9, 19, 10, 0), runs=[], **game) == "evening"
    assert schedule.due(_et(2026, 9, 20, 11, 30), runs=[], **game) is None
    assert schedule.due(_et(2026, 9, 20, 12, 45), runs=[done], **game) == "close"
    assert schedule.due(_et(2026, 9, 20, 13, 1), runs=[], **game) is None


def test_the_run_log_keeps_the_latest_state_of_each_run(tmp_path):
    schedule.record(tmp_path, {"run_id": "a", "game_id": "g", "slot": "close", "status": "started",
                               "started_at": "2026-09-20T16:45:00+00:00"})
    schedule.record(tmp_path, {"run_id": "a", "status": "done", "report": "r.html"})
    schedule.record(tmp_path, {"run_id": "b", "game_id": "g", "slot": "evening",
                               "status": "started", "started_at": "2026-09-18T23:00:00+00:00"})
    runs = {r["run_id"]: r for r in schedule.runs(tmp_path)}
    assert runs["a"]["status"] == "done" and runs["a"]["slot"] == "close"
    assert runs["b"]["status"] == "started"


# ---------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------

@pytest.fixture
def app(tmp_path, monkeypatch):
    settings = SimpleNamespace(access_token="tok-123", data_dir=tmp_path,
                               output_dir=tmp_path / "out")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "2026-09-20_CLE-at-TB.html").write_text("<p>report</p>", encoding="utf-8")
    monkeypatch.setattr(main, "_settings", lambda: settings)
    main.JOBS.clear()
    return settings, TestClient(main.app)


def test_nothing_is_served_without_the_token(app):
    _, client = app
    assert client.get("/").status_code == 404
    assert client.get("/report/2026-09-20_CLE-at-TB.html").status_code == 404
    assert client.post("/api/tick").status_code == 404
    assert client.get("/", headers={"x-access-token": "wrong"}).status_code == 404


def test_the_token_in_a_link_sets_a_cookie_that_carries_the_rest(app):
    _, client = app
    first = client.get("/?k=tok-123")
    assert first.status_code == 200 and main.TOKEN_COOKIE in first.cookies
    assert client.get("/report/2026-09-20_CLE-at-TB.html").text == "<p>report</p>"
    assert client.get("/report/..%2F..%2Fsecret.html").status_code == 404


def test_a_tick_runs_a_due_slot_once_and_holds_until_it_ends(app, monkeypatch):
    settings, client = app
    kickoff = datetime.now(timezone.utc) + timedelta(minutes=15)
    game = SimpleNamespace(game_id="2026_02_CLE_TB", kickoff_utc=kickoff)
    monkeypatch.setattr(main, "_next_game", lambda: game)
    ran = []

    async def fake_steps(job, steps):
        ran.append([step[0] for step in steps])
        job.output_path = str(settings.output_dir / "2026-09-20_CLE-at-TB.html")
        job.status = "done"

    monkeypatch.setattr(main, "_run_steps", fake_steps)
    headers = {"x-access-token": "tok-123"}
    first = client.post("/api/tick", headers=headers).json()
    assert first["ran"] == "close" and first["status"] == "done"
    # The snapshot is taken before the build.
    assert ran == [["props", "build"]]
    second = client.post("/api/tick", headers=headers).json()
    assert second["ran"] is None and len(ran) == 1
    logged = schedule.runs(settings.data_dir)
    assert len(logged) == 1 and logged[0]["status"] == "done"
    assert logged[0]["report"] == "2026-09-20_CLE-at-TB.html"


def test_a_tick_outside_both_slots_does_nothing(app, monkeypatch):
    _, client = app
    game = SimpleNamespace(game_id="g", kickoff_utc=datetime.now(timezone.utc) + timedelta(days=6))
    monkeypatch.setattr(main, "_next_game", lambda: game)
    monkeypatch.setattr(main, "_run_steps", lambda *a: pytest.fail("nothing should run"))
    body = client.post("/api/tick", headers={"x-access-token": "tok-123"}).json()
    now_et = datetime.now(ET)
    if now_et.weekday() == 4 and now_et.hour >= 19:
        pytest.skip("the evening slot of a game six days out can be open on a Friday night")
    assert body["ran"] is None


def test_only_one_build_runs_at_a_time(app, monkeypatch):
    _, client = app
    main.JOBS["x"] = main.Job(id="x", label="build")
    body = client.post("/api/generate", headers={"x-access-token": "tok-123"})
    assert body.status_code == 409 and body.json()["job_id"] == "x"


def test_the_closing_snapshot_runs_even_while_a_manual_build_is_going(app, monkeypatch):
    settings, client = app
    kickoff = datetime.now(timezone.utc) + timedelta(minutes=15)
    monkeypatch.setattr(main, "_next_game",
                        lambda: SimpleNamespace(game_id="g", kickoff_utc=kickoff))
    main.JOBS["manual"] = main.Job(id="manual", label="build")
    ran = []

    async def fake_steps(job, steps):
        ran.append([step[0] for step in steps])
        job.status = "done"

    monkeypatch.setattr(main, "_run_steps", fake_steps)
    body = client.post("/api/tick", headers={"x-access-token": "tok-123"}).json()
    assert body["ran"] == "close" and ran == [["props"]]


def test_a_snapshot_on_its_own_is_not_a_failed_run(monkeypatch):
    import asyncio

    job = main.Job(id="j", label="close slot")

    class Done:
        returncode = 0

        def __init__(self):
            async def lines():
                yield b"CLE at TB - props: snapshot taken\n"
            self.stdout = lines()

        async def wait(self):
            return 0

    async def fake_exec(*args, **kwargs):
        return Done()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    asyncio.run(main._run_steps(job, [["props", "--date", "today"]]))
    assert job.status == "done"
    failed = main.Job(id="k", label="build")
    asyncio.run(main._run_steps(failed, [["build", "--date", "today"]]))
    assert failed.status == "failed" and "without writing a report" in failed.error
