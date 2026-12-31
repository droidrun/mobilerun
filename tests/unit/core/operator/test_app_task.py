"""Interleaved phone tasks with in-memory observations and a virtual clock."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from mobilerun_core.testing import FakeDevice

from mobilerun.core.operator import AppTask
from tests.support.devices import FakeDriver, fake_device

FIRST = "com.example.fake"
SECOND = "com.example.reader"


@pytest.fixture
def clock(monkeypatch):
    now = [0.0]
    waits = []

    async def wait(device, seconds):
        assert seconds > 0
        waits.append(seconds)
        now[0] += seconds

    monkeypatch.setattr("mobilerun.core.operator.app_task.perf_counter", lambda: now[0])
    monkeypatch.setattr(FakeDevice, "wait", wait)
    return now, waits


@pytest.mark.anyio
async def test_other_work_counts_toward_the_wait_and_rechecks_use_fresh_screens(clock):
    now, waits = clock
    events = []
    observations = []

    async def start(device, screen):
        observations.append(screen)
        events.append(("start", screen.focused_app, now[0]))
        if screen.focused_app == SECOND:
            now[0] += 3

    def ready(screen):
        observations.append(screen)
        events.append(("check", screen.focused_app, now[0]))
        return now[0] >= 10

    jobs = [
        AppTask(app_id=FIRST, start=start, ready=ready, check_after=5),
        AppTask(app_id=SECOND, start=start),
    ]
    async with FakeDevice.build() as phone:
        await AppTask.run_all(phone, jobs, timeout=20)
        assert phone.calls == [("start_app", SECOND), ("start_app", FIRST)]

    assert events == [
        ("start", FIRST, 0),
        ("start", SECOND, 0),
        ("check", FIRST, 5),
        ("check", FIRST, 10),
    ]
    assert waits == [2, 5]
    assert len({id(screen) for screen in observations}) == 4


@pytest.mark.anyio
async def test_early_wakeup_waits_the_remainder_before_reading(clock, monkeypatch):
    now, waits = clock

    async def short_wait(device, seconds):
        waits.append(seconds)
        now[0] += min(seconds, 0.75)

    monkeypatch.setattr(FakeDevice, "wait", short_wait)
    ready = Mock(return_value=True)
    job = AppTask(app_id=FIRST, start=AsyncMock(), ready=ready, check_after=1)
    async with FakeDevice.build() as phone:
        await AppTask.run_all(phone, [job], timeout=2)
    assert waits == [1, 0.25]
    ready.assert_called_once()


@pytest.mark.anyio
async def test_recheck_reads_changed_ui_instead_of_the_start_result(monkeypatch):
    driver = FakeDriver()
    driver.ui_tree["a11y_tree"][0]["text"] = "Build 41 succeeded"
    checks = []

    async def wait(device, seconds):
        now[0] += seconds
        if now[0] == 4:
            driver.ui_tree["a11y_tree"][0]["text"] = "Build 42 succeeded"

    def ready(screen):
        checks.append(now[0])
        return bool(screen.find_nodes(text="Build 42 succeeded"))

    now = [0.0]
    monkeypatch.setattr("mobilerun.core.operator.app_task.perf_counter", lambda: now[0])
    async with fake_device(driver=driver) as phone:
        monkeypatch.setattr(type(phone), "wait", wait)
        job = AppTask(
            app_id="example.app", start=AsyncMock(), ready=ready, check_after=2
        )
        await AppTask.run_all(phone, [job], timeout=5)
    assert checks == [2, 4]


@pytest.mark.anyio
@pytest.mark.parametrize("delay, order", [(2, [SECOND, FIRST]), (5, [FIRST, SECOND])])
async def test_earliest_check_wins_with_submission_order_for_ties(clock, delay, order):
    checked = []

    def ready(screen):
        checked.append(screen.focused_app)
        return True

    jobs = [
        AppTask(app_id=FIRST, start=AsyncMock(), ready=ready, check_after=5),
        AppTask(app_id=SECOND, start=AsyncMock(), ready=ready, check_after=delay),
    ]
    async with FakeDevice.build() as phone:
        await AppTask.run_all(phone, jobs, timeout=10)
    assert checked == order
    assert sum(clock[1]) == 5


@pytest.mark.anyio
async def test_overdue_check_runs_before_another_start(clock):
    now, waits = clock
    events = []

    async def start(device, screen):
        events.append(screen.focused_app)
        if screen.focused_app == SECOND:
            now[0] += 6

    def ready(screen):
        events.append("checked")
        return True

    async with FakeDevice.build() as phone:
        jobs = [
            AppTask(app_id=FIRST, start=start, ready=ready, check_after=4),
            AppTask(app_id=SECOND, start=start),
            AppTask(app_id="com.example.third", start=start),
        ]
        await AppTask.run_all(phone, jobs, timeout=10)
    assert events == [FIRST, SECOND, "checked", "com.example.third"]
    assert not waits


@pytest.mark.anyio
async def test_slow_checks_do_not_starve_unstarted_apps(clock):
    now, _ = clock
    turns = []

    async def start(device, screen):
        turns.append(screen.focused_app)
        if screen.focused_app == SECOND:
            now[0] += 2

    def ready(screen):
        turns.append("checked " + screen.focused_app)
        now[0] += 2
        return True

    third = "com.example.third"
    jobs = [
        AppTask(app_id=FIRST, start=start, ready=ready, check_after=1),
        AppTask(app_id=SECOND, start=start, ready=ready, check_after=1),
        AppTask(app_id=third, start=start),
    ]
    async with FakeDevice.build() as phone:
        await AppTask.run_all(phone, jobs, timeout=10)
    assert turns == [FIRST, SECOND, "checked " + FIRST, third, "checked " + SECOND]


@pytest.mark.anyio
async def test_foreground_drift_stops_the_run_without_taking_back_the_phone(clock):
    async def leave(device, screen):
        await device.start_app("com.example.other")

    ready = Mock(return_value=True)
    async with FakeDevice.build() as phone:
        job = AppTask(app_id=FIRST, start=leave, ready=ready, check_after=2)
        with pytest.raises(RuntimeError, match="foreground"):
            await AppTask.run_all(phone, [job], timeout=10)
        assert phone.calls == [("start_app", "com.example.other")]
    ready.assert_not_called()


@pytest.mark.anyio
async def test_failed_switch_never_dispatches_to_the_old_app():
    # This driver acknowledges start_app but leaves the original tree unchanged.
    start = AsyncMock()
    async with fake_device(driver=FakeDriver()) as phone:
        with pytest.raises(RuntimeError, match="foreground"):
            await AppTask.run_all(
                phone, [AppTask(app_id=SECOND, start=start)], timeout=10
            )
    start.assert_not_awaited()


@pytest.mark.anyio
async def test_app_label_alone_cannot_authorize_a_turn():
    driver = FakeDriver()
    driver.ui_tree["phone_state"] = {"currentApp": FIRST}
    start = AsyncMock()
    async with fake_device(driver=driver) as phone:
        with pytest.raises(RuntimeError, match="foreground"):
            await AppTask.run_all(
                phone, [AppTask(app_id=FIRST, start=start)], timeout=10
            )
    start.assert_not_awaited()
    assert all(call[0] != "start_app" for call in driver.calls)


@pytest.mark.anyio
async def test_expired_observation_cannot_trigger_switch_or_start(clock, monkeypatch):
    now, _ = clock
    observe = FakeDevice.observe

    async def slow_read(device, *, screenshot):
        screen = await observe(device, screenshot=screenshot)
        now[0] += 5
        return screen

    monkeypatch.setattr(FakeDevice, "observe", slow_read)
    start = AsyncMock()
    async with FakeDevice.build() as phone:
        with pytest.raises(TimeoutError):
            await AppTask.run_all(
                phone, [AppTask(app_id=SECOND, start=start)], timeout=4
            )
        assert not phone.calls
    start.assert_not_awaited()


@pytest.mark.anyio
async def test_expired_switch_does_not_request_another_screen(clock, monkeypatch):
    now, _ = clock
    switch = FakeDevice.start_app
    observe = FakeDevice.observe
    reads = []

    async def slow_switch(device, app_id):
        await switch(device, app_id)
        now[0] += 5

    async def read(device, *, screenshot):
        reads.append(now[0])
        return await observe(device, screenshot=screenshot)

    monkeypatch.setattr(FakeDevice, "start_app", slow_switch)
    monkeypatch.setattr(FakeDevice, "observe", read)
    start = AsyncMock()
    async with FakeDevice.build() as phone:
        with pytest.raises(TimeoutError):
            await AppTask.run_all(
                phone, [AppTask(app_id=SECOND, start=start)], timeout=4
            )
    assert reads == [0]
    start.assert_not_awaited()


@pytest.mark.anyio
async def test_timeout_bounds_retries_and_never_restarts_the_job(clock):
    start = AsyncMock()
    ready = Mock(return_value=False)
    job = AppTask(app_id=FIRST, start=start, ready=ready, check_after=3)
    async with FakeDevice.build() as phone:
        with pytest.raises(TimeoutError):
            await AppTask.run_all(phone, [job], timeout=7)
    assert clock[1] == [3, 3, 1]
    start.assert_awaited_once()
    assert ready.call_count == 2


@pytest.mark.anyio
async def test_cancel_drops_pending_checks_and_cleans_up_active_turn():
    entered = asyncio.Event()
    cleaned = asyncio.Event()

    async def block(device, screen):
        try:
            entered.set()
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    ready = Mock(return_value=True)
    jobs = [
        AppTask(app_id=FIRST, start=AsyncMock(), ready=ready, check_after=60),
        AppTask(app_id=SECOND, start=block),
    ]
    async with FakeDevice.build() as phone:
        run = asyncio.create_task(AppTask.run_all(phone, jobs, timeout=30))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
        finally:
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run
        assert cleaned.is_set()
        ready.assert_not_called()


@pytest.mark.anyio
async def test_pending_cancel_prevents_the_next_app_switch():
    async def cancel(device, screen):
        asyncio.current_task().cancel()

    second = AsyncMock()
    jobs = [AppTask(app_id=FIRST, start=cancel), AppTask(app_id=SECOND, start=second)]
    async with FakeDevice.build() as phone:
        run = asyncio.create_task(AppTask.run_all(phone, jobs, timeout=10))
        with pytest.raises(asyncio.CancelledError):
            await run
        second.assert_not_awaited()
        assert not phone.calls


@pytest.mark.parametrize("app_id", ["", "App B", "app/name", " com.example.fake"])
def test_invalid_app_ids_are_rejected(app_id):
    with pytest.raises(ValueError, match="app_id"):
        AppTask(app_id=app_id, start=AsyncMock())


@pytest.mark.parametrize("delay", [0, -1, True, float("nan"), float("inf"), None])
def test_invalid_check_delays_are_rejected(delay):
    with pytest.raises(ValueError, match="check_after"):
        AppTask(app_id=FIRST, start=AsyncMock(), ready=Mock(), check_after=delay)


@pytest.mark.anyio
async def test_conflicting_jobs_are_rejected_before_device_use():
    start = AsyncMock()
    job = AppTask(app_id=FIRST, start=start)
    async with FakeDevice.build() as phone:
        with pytest.raises(ValueError, match="app_id"):
            await AppTask.run_all(phone, [job, job], timeout=10)
        assert not phone.calls
    start.assert_not_awaited()
