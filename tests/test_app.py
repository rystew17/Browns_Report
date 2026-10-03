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
    week = tmp_path / "out" / "slate" / "2026-wk04"
    week.mkdir(parents=True)
    (week / "index.html").write_text("<p>week</p>", encoding="utf-8")
    (week / "ind-at-was.html").write_text("<p>game</p>", encoding="utf-8")
    monkeypatch.setattr(main, "_settings", lambda: settings)
    # The tick and the status page both ask what week the slate would build.
    # Reading that from the corpus would put a download in an offline test, so
    # every test says what it wants the answer to be.
    monkeypatch.setattr(main, "_next_slate",
                        lambda: (_ for _ in ()).throw(LookupError("no slate in this test")))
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


# ---------------------------------------------------------------------------
# Run logs, retry and rebuild
# ---------------------------------------------------------------------------


def _fake_process(monkeypatch, outcomes):
    """Each subprocess call pops (lines, returncode) off `outcomes`."""
    import asyncio

    calls = []

    class Process:
        def __init__(self, lines, code):
            async def stream():
                for line in lines:
                    yield (line + "\n").encode()
            self.stdout = stream()
            self.returncode = code

        async def wait(self):
            return self.returncode

    async def fake_exec(*args, **kwargs):
        calls.append(args[3])
        lines, code = outcomes.pop(0)
        return Process(lines, code)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    return calls


def test_a_failed_build_is_retried_while_its_slot_is_open(app, monkeypatch):
    settings, client = app
    kickoff = datetime.now(timezone.utc) + timedelta(minutes=15)
    monkeypatch.setattr(main, "_next_game",
                        lambda: SimpleNamespace(game_id="g", kickoff_utc=kickoff))
    report = str(settings.output_dir / "2026-09-20_CLE-at-TB.html")
    calls = _fake_process(monkeypatch, [
        (["snapshot taken"], 0),
        (["gathering sources ...", "Traceback: source timed out"], 1),
        (["gathering sources ...", report], 0),
    ])
    body = client.post("/api/tick", headers={"x-access-token": "tok-123"}).json()
    # the snapshot is not taken twice: only the failed build is retried
    assert calls == ["props", "build", "build"]
    assert body["status"] == "done"
    (run,) = schedule.runs(settings.data_dir)
    assert run["status"] == "done" and run["attempts"] == 2
    saved = main.log_path(settings.data_dir, run["run_id"]).read_text(encoding="utf-8")
    assert "source timed out" in saved and "retrying build (attempt 2)" in saved


def test_a_slot_that_has_shut_is_not_retried(app, monkeypatch):
    settings, client = app
    # the closing slot shuts five minutes before kickoff: already shut
    kickoff = datetime.now(timezone.utc) + timedelta(minutes=5) - timedelta(seconds=1)
    monkeypatch.setattr(main, "_next_game",
                        lambda: SimpleNamespace(game_id="g", kickoff_utc=kickoff))
    monkeypatch.setattr(schedule, "due", lambda *a, **k: schedule.CLOSE)
    calls = _fake_process(monkeypatch, [(["ok"], 0), (["boom"], 1)])
    body = client.post("/api/tick", headers={"x-access-token": "tok-123"}).json()
    assert calls == ["props", "build"] and body["status"] == "failed"
    (run,) = schedule.runs(settings.data_dir)
    assert run["attempts"] == 1 and run["error"] == "build exited with code 1"


def test_a_run_log_is_served_behind_the_token_and_only_by_run_id(app):
    settings, client = app
    path = main.log_path(settings.data_dir, "0123456789ab")
    path.parent.mkdir(parents=True)
    path.write_text("Traceback: the whole story\n", encoding="utf-8")
    headers = {"x-access-token": "tok-123"}
    assert client.get("/api/log/0123456789ab", headers=headers).text == "Traceback: the whole story\n"
    assert client.get("/api/log/0123456789ab").status_code == 404
    assert client.get("/api/log/..%2F..%2Fsecret", headers=headers).status_code == 404
    assert client.get("/api/log/ffffffffffff", headers=headers).status_code == 404


def test_a_failed_slot_is_rebuilt_as_of_its_close_once(app, monkeypatch):
    settings, client = app
    kickoff = datetime(2026, 9, 20, 17, 0, tzinfo=timezone.utc)
    schedule.record(settings.data_dir, {"run_id": "e0b616f11e95", "game_id": "2026_02_CLE_TB",
                                        "slot": "close", "status": "started",
                                        "started_at": "2026-09-20T16:45:03+00:00"})
    schedule.record(settings.data_dir, {"run_id": "e0b616f11e95", "status": "failed",
                                        "error": "build exited with code 1"})
    monkeypatch.setattr(main, "_game_by_id",
                        lambda gid: SimpleNamespace(game_id=gid, kickoff_utc=kickoff))
    ran = []

    async def fake_steps(job, steps):
        ran.append(steps)
        job.output_path = str(settings.output_dir / "2026-09-20_CLE-at-TB.html")
        job.status = "done"

    monkeypatch.setattr(main, "_run_steps", fake_steps)
    headers = {"x-access-token": "tok-123"}
    body = client.post("/api/rebuild/e0b616f11e95", headers=headers).json()
    assert body["as_of"] == "2026-09-20T16:55:00+00:00"
    assert ran == [[["build", "--game-id", "2026_02_CLE_TB", "--as-of", "2026-09-20T16:55:00+00:00"]]]
    runs = {r["run_id"]: r for r in schedule.runs(settings.data_dir)}
    rebuilt = runs[body["job_id"]]
    assert rebuilt["status"] == "done" and rebuilt["rebuild_of"] == "e0b616f11e95"
    # the slot has its report now, and a done run is never rebuilt
    again = client.post("/api/rebuild/e0b616f11e95", headers=headers)
    assert again.status_code == 409
    assert client.post(f"/api/rebuild/{body['job_id']}", headers=headers).status_code == 409


def test_a_failed_slot_stays_listed_until_something_rebuilds_it():
    runs = [
        {"run_id": "a" * 12, "game_id": "2026_02_CLE_TB", "slot": "close", "status": "failed",
         "error": "build exited with code 1", "log": "aaaaaaaaaaaa.log"},
        {"run_id": "b" * 12, "game_id": "2026_02_CLE_TB", "slot": "evening", "status": "done"},
        {"run_id": "c" * 12, "game_id": "2026_03_CAR_CLE", "slot": "evening", "status": "failed"},
        {"run_id": "d" * 12, "game_id": "2026_03_CAR_CLE", "slot": "evening", "status": "done",
         "rebuild_of": "c" * 12},
    ]
    listed = main.unrecovered(runs)
    assert [(r["game_id"], r["slot"]) for r in listed] == [("2026_02_CLE_TB", "close")]
    assert listed[0]["log"] is True


def test_a_share_link_opens_that_report_and_nothing_else(app):
    settings, client = app
    name = "2026-09-20_CLE-at-TB.html"
    headers = {"x-access-token": "tok-123"}
    url = client.get(f"/api/share/{name}", headers=headers).json()["url"]
    assert url.endswith(main.share_path(name, "tok-123"))
    link = url[len("http://testserver"):]
    fresh = TestClient(main.app)                      # somebody else, no token, no cookie
    assert fresh.get(link).text == "<p>report</p>"
    # and it carries nothing else: not the app, not another report, not a build
    assert fresh.get("/").status_code == 404
    assert fresh.get("/api/reports").status_code == 404
    assert fresh.post("/api/generate").status_code == 404
    signature = link.split("s=")[1]
    (settings.output_dir / "other.html").write_text("<p>other</p>", encoding="utf-8")
    assert fresh.get(f"/share/other.html?s={signature}").status_code == 404
    assert fresh.get(f"/share/{name}?s=0" + signature[1:]).status_code == 404
    assert fresh.get(f"/share/{name}").status_code == 404


def test_a_share_link_is_the_plain_link_when_nothing_is_gated(tmp_path, monkeypatch):
    settings = SimpleNamespace(access_token="", data_dir=tmp_path, output_dir=tmp_path / "out")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "r.html").write_text("<p>r</p>", encoding="utf-8")
    monkeypatch.setattr(main, "_settings", lambda: settings)
    client = TestClient(main.app)
    assert client.get("/api/share/r.html").json()["url"].endswith("/report/r.html")


def test_a_share_link_is_https_when_the_proxy_ended_the_tls(app):
    _, client = app
    url = client.get("/api/share/2026-09-20_CLE-at-TB.html",
                     headers={"x-access-token": "tok-123", "x-forwarded-proto": "https"}).json()["url"]
    assert url.startswith("https://")


# ---------------------------------------------------------------------------
# The slate's own slots and pages
# ---------------------------------------------------------------------------

def test_the_slate_slots_are_thursday_evening_and_sunday_morning():
    week_opens = _et(2026, 10, 1, 20, 15)   # Thursday night opens the week
    now = _et(2026, 10, 4, 9, 0)            # a Sunday morning
    kickoff = _et(2026, 10, 4, 13, 0)
    by_name = {s.name: s for s in schedule.slate_slots(week_opens, kickoff)}
    assert by_name[schedule.SLATE_SUNDAY].opens == _et(2026, 10, 4, 8, 0)
    assert by_name[schedule.SLATE_THURSDAY].opens == _et(2026, 10, 1, 17, 0)
    # A slot shuts before the first game it would otherwise project in the
    # future tense while it is being played.
    assert by_name[schedule.SLATE_SUNDAY].shuts == kickoff - timedelta(minutes=20)
    assert by_name[schedule.SLATE_SUNDAY].holds(now)


def test_thursdays_slot_does_not_reopen_on_sunday():
    """Both slots of the week are listed, because the page shows the week's
    whole schedule, but only the one whose window holds now can run: a
    twelve-hour window is long enough to catch up after an outage and short
    enough that Thursday's build cannot fire three days late."""
    week_opens = _et(2026, 10, 1, 20, 15)
    sunday = _et(2026, 10, 4, 9, 0)
    slots = schedule.slate_slots(week_opens, _et(2026, 10, 4, 13, 0))
    open_now = {s.name for s in slots if s.holds(sunday)}
    assert {s.name for s in slots} == {schedule.SLATE_THURSDAY, schedule.SLATE_SUNDAY}
    assert open_now == {schedule.SLATE_SUNDAY}
    due = dict(key="slate:2026-wk04", week_opens=week_opens,
               next_kickoff=_et(2026, 10, 4, 13, 0))
    assert schedule.slate_due(sunday, runs=[], **due) == schedule.SLATE_SUNDAY
    # And once it has run, it does not run again.
    ran = [{"game_id": "slate:2026-wk04", "slot": schedule.SLATE_SUNDAY, "status": "done"}]
    assert schedule.slate_due(sunday, runs=ran, **due) is None


def test_a_tick_builds_the_slate_when_no_game_slot_is_due(app, monkeypatch):
    settings, client = app
    # Cleveland's game is a week away, so neither preview slot is open.
    game = SimpleNamespace(game_id="2026_05_CLE_X",
                           kickoff_utc=datetime.now(timezone.utc) + timedelta(days=6))
    monkeypatch.setattr(main, "_next_game", lambda: game)
    week = SimpleNamespace(season=2026, week=4, to_project=range(15), finished_ids=("a",))
    now = datetime.now(timezone.utc)
    monkeypatch.setattr(main, "_next_slate",
                        lambda: (week, now - timedelta(days=2), now + timedelta(hours=3)))
    # Put "now" inside a slate window by making one open: the slot the app
    # offers is whichever of Thursday or Sunday the clock is in, so this test
    # drives the decision through schedule.slate_due rather than the calendar.
    monkeypatch.setattr(schedule, "slate_due", lambda *a, **k: schedule.SLATE_SUNDAY)
    monkeypatch.setattr(schedule, "slate_slots", lambda *a, **k: (
        schedule.Slot(schedule.SLATE_SUNDAY, datetime.now(timezone.utc) - timedelta(hours=1),
                      datetime.now(timezone.utc) + timedelta(hours=1)),))
    ran = []

    async def fake_steps(job, steps):
        ran.append([step[0] for step in steps])
        job.output_path = str(settings.output_dir / "slate" / "2026-wk04" / "index.html")
        job.status = "done"

    monkeypatch.setattr(main, "_run_steps", fake_steps)
    body = client.post("/api/tick", headers={"x-access-token": "tok-123"}).json()
    assert body["ran"] == schedule.SLATE_SUNDAY
    assert body["game"] == schedule.slate_key(2026, 4)
    assert ran == [["slate"]]
    logged = schedule.runs(settings.data_dir)
    assert len(logged) == 1 and logged[0]["game_id"] == schedule.slate_key(2026, 4)


def test_one_share_link_opens_every_page_of_its_week_and_nothing_else(app):
    settings, client = app
    link = client.get("/api/share/slate/2026-wk04/index.html",
                      headers={"x-access-token": "tok-123"}).json()["url"]
    path = link.split("://", 1)[1].split("/", 1)[1]

    fresh = TestClient(main.app)
    opened = fresh.get("/" + path)
    assert opened.status_code == 200 and opened.text == "<p>week</p>"
    # The pages link to each other with relative hrefs, which carry no query
    # string: the cookie the first page set is what carries the grant.
    nextpage = fresh.get("/share/slate/2026-wk04/ind-at-was.html")
    assert nextpage.status_code == 200 and nextpage.text == "<p>game</p>"

    # And it is a key to that week alone.
    assert fresh.get("/report/2026-09-20_CLE-at-TB.html").status_code == 404
    assert fresh.get("/share/2026-09-20_CLE-at-TB.html").status_code == 404
    assert fresh.post("/api/slate").status_code == 404
    assert fresh.get("/").status_code == 404


def test_a_weeks_link_does_not_open_another_week(app):
    _, client = app
    link = client.get("/api/share/slate/2026-wk04/index.html",
                      headers={"x-access-token": "tok-123"}).json()["url"]
    signature = link.split("s=")[1]
    other = TestClient(main.app).get(f"/share/slate/2026-wk05/index.html?s={signature}")
    assert other.status_code == 404


def test_the_reports_list_names_a_week_once_with_its_games(app):
    _, client = app
    rows = client.get("/api/reports", headers={"x-access-token": "tok-123"}).json()
    kinds = {r["kind"] for r in rows}
    assert kinds == {"preview", "slate"}
    week = next(r for r in rows if r["kind"] == "slate")
    assert week["name"] == "slate/2026-wk04/index.html"
    assert week["games"] == 1 and "Week" in week["label"]


def test_a_friday_build_looks_forward_to_its_own_sunday_not_the_one_just_gone():
    """The slots belong to the week being built. Anchored on the clock, a
    Friday's Sunday slot landed on the Sunday before it, which belongs to the
    week already played, and the status page offered a window five days shut.
    """
    week_opens = _et(2026, 10, 1, 20, 15)    # Thursday of week 4
    slots = {s.name: s for s in schedule.slate_slots(week_opens)}
    assert slots[schedule.SLATE_SUNDAY].opens == _et(2026, 10, 4, 8, 0)
    assert slots[schedule.SLATE_THURSDAY].opens == _et(2026, 10, 1, 17, 0)
    # A week that opens on its Sunday (no Thursday game) keeps the same Sunday.
    no_thursday = {s.name: s for s in schedule.slate_slots(_et(2026, 11, 8, 13, 0))}
    assert no_thursday[schedule.SLATE_SUNDAY].opens == _et(2026, 11, 8, 8, 0)
    assert no_thursday[schedule.SLATE_THURSDAY].opens == _et(2026, 11, 5, 17, 0)


def test_a_finished_build_is_named_the_way_a_url_names_it(app):
    """The page opens what a build wrote. A preview writes into the output
    directory, where its own filename is the whole name, but a slate writes
    `slate/2026-wk04/index.html` and the basename alone sent the reader to
    /report/index.html, which is nothing.
    """
    settings, _ = app
    slate = settings.output_dir / "slate" / "2026-wk04" / "index.html"
    preview = settings.output_dir / "2026-09-20_CLE-at-TB.html"
    assert main._relative_output(str(slate)) == "slate/2026-wk04/index.html"
    assert main._relative_output(str(preview)) == "2026-09-20_CLE-at-TB.html"
    assert main._relative_output(None) == ""
    # A path from somewhere else keeps its own name rather than raising.
    assert main._relative_output("/tmp/elsewhere.html") == "elsewhere.html"
