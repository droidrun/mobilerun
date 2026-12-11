import pytest
from mobilerun_core import ActionCall, ActionEvent, AsyncDevice, UnsupportedOperation

from tests.support import devices


@pytest.mark.anyio
async def test_fake_dispatches_native_actions_in_order() -> None:
    driver = devices.FakeDriver()
    async with devices.fake_device(driver=driver) as phone:
        await phone.tap(10, 20)
        await phone.type("example", clear=True)
        await phone.key("home")
        await phone.swipe(1, 2, 3, 4, ms=125)
        await phone.start_app("example.app")

    assert [name for name, _, _ in driver.calls] == [
        "tap",
        "input_text",
        "press_button",
        "swipe",
        "start_app",
    ]
    assert driver.calls[0][1] == (10, 20)
    assert driver.calls[1][2]["clear"] is True
    assert driver.calls[3][2]["duration_ms"] == 125


@pytest.mark.anyio
async def test_fake_scripts_observation_and_screenshot() -> None:
    driver = devices.FakeDriver()
    driver.ui_tree["phone_state"] = {"packageName": "scripted.app"}
    async with devices.fake_device(driver=driver) as phone:
        assert (await phone.observe(screenshot=True)).focused_app == "scripted.app"
        assert await phone.screenshot_bytes() == driver.screenshot_bytes


@pytest.mark.anyio
async def test_fake_runs_core_action_hooks() -> None:
    driver = devices.FakeDriver()
    events: list[str] = []

    async def before(device: AsyncDevice, call: ActionCall) -> None:
        assert device is phone
        assert not driver.calls
        events.append(call.action.name)

    async def after(device: AsyncDevice, event: ActionEvent) -> None:
        assert device is phone
        assert driver.calls == [("tap", (1, 2), {})]
        events.append(event.action.name)

    async with devices.fake_device(driver=driver) as phone:
        async with phone.use_action_hooks(before=before, after=after):
            await phone.tap(1, 2)
    assert events == ["tap", "tap"]


@pytest.mark.anyio
async def test_fake_does_not_dispatch_unsupported_verb() -> None:
    driver = devices.FakeDriver(supported=set())
    async with devices.fake_device(driver=driver) as phone:
        with pytest.raises(UnsupportedOperation):
            await phone.tap(1, 2)
    assert driver.calls == []


@pytest.mark.anyio
async def test_fake_scripts_apps_files_clipboard_and_failures() -> None:
    failure = RuntimeError("scripted failure")
    driver = devices.FakeDriver(
        apps=[{"packageName": "example.app"}],
        files={"/sdcard/example": b"content"},
        clipboard="initial",
        failures={"tap": failure},
    )
    async with devices.fake_device(driver=driver) as phone:
        assert len(await phone.list_apps()) == 1
        assert await phone.pull_file("/sdcard/example") == b"content"
        with pytest.raises(RuntimeError, match="scripted failure"):
            await phone.tap(1, 2)

    # Core does not expose a clipboard route for independent injected drivers.
    assert await driver.get_clipboard() == "initial"
    await driver.set_clipboard("updated")
    assert await driver.get_clipboard() == "updated"
