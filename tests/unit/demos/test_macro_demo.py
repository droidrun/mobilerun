"""Exercise the local macro demo without ADB."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner
from mobilerun_core import Action, DeviceDisconnectedError

from mobilerun.macro import load_macro
from tests.demos import macro_demo
from tests.support.devices import FakeDriver, fake_device


def test_macro_demo_replays_the_recorded_actions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    macro_dir = tmp_path / "macros"
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(macro_dir))
    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path / "runs"))
    driver = FakeDriver()

    async def run() -> None:
        async with fake_device(driver=driver) as phone:
            await macro_demo.main(phone)

    asyncio.run(run())

    actions = [
        ("press_button", ("home",), {}),
        ("start_app", ("com.android.settings",), {"activity": None}),
        ("tap", (200, 200), {}),
        ("press_button", ("home",), {}),
    ]
    assert [call for call in driver.calls if call[0] != "get_ui_tree"] == actions * 2
    steps = load_macro(macro_dir / "settings-demo" / "v1.jsonl")
    assert steps[2].action == Action("tap", {"x": 200, "y": 200}, "device")


@pytest.mark.parametrize("args, serial", [([], ""), (["--fake"], "configured-serial")])
def test_macro_demo_runs_offline_without_opening_a_connection(
    tmp_path, monkeypatch, args, serial
):
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path / "runs"))

    def forbid_connection(*args, **kwargs):
        pytest.fail("Offline demo tried to open a real device connection")

    monkeypatch.setattr(
        "mobilerun.cli.devices.base.device.open_client", forbid_connection
    )
    result = CliRunner().invoke(
        macro_demo.cli,
        args,
        env={"ANDROID_SERIAL": serial, "MOBILERUN_USER_CONFIG_DIR": str(tmp_path)},
    )
    assert result.exit_code == 0, result.output
    assert "Recorded 4 actions" in result.output
    assert "Built macro" in result.output
    assert "Replayed 4 actions" in result.output


@pytest.mark.parametrize(
    "explicit, serial, reachable, backend",
    [
        (None, "", True, None),
        (None, "", False, None),
        (None, "adb-1", True, "local-android-adb"),
        ("chosen", "adb-1", True, "local-android-adb"),
    ],
)
def test_macro_demo_resolves_device_and_reports_connection_failure(
    tmp_path, monkeypatch, explicit, serial, reachable, backend
):
    device_id = "9bfe222d-ec3c-47d1-a4ca-ff8fbe8f7fe6"
    config = tmp_path / "mobilerun.yaml"
    config.write_text(f"device:\n  serial: {device_id}\n")
    monkeypatch.setenv("MOBILERUN_CONFIG", str(config))
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path / "runs"))
    driver = FakeDriver()

    class Run:
        connect = AsyncMock(
            side_effect=None if reachable else DeviceDisconnectedError("private detail")
        )

    @asynccontextmanager
    async def open_client(**kwargs):
        async with fake_device(driver=driver) as phone:
            Run.connect.return_value = phone
            yield Run()

    monkeypatch.setattr("mobilerun.cli.devices.base.device.open_client", open_client)
    monkeypatch.setattr("mobilerun_core.LocalDevices.get", Run.connect)
    monkeypatch.setattr("mobilerun_core.domains.CloudDevices.get", Run.connect)
    args = ["--device", explicit] if explicit else []
    result = CliRunner().invoke(macro_demo.cli, args, env={"ANDROID_SERIAL": serial})
    target = explicit or serial or device_id
    assert Run.connect.await_count == 1
    assert Run.connect.await_args.args == (target,)
    assert Run.connect.await_args.kwargs.get("backend") == backend
    if reachable:
        assert result.exit_code == 0, result.output
        assert "Replayed 4 actions" in result.output
    else:
        assert result.exit_code == 1
        assert result.output.splitlines() == [
            f"Error: Device {device_id} is not reachable; start it or run `mobilerun device set-default`."
        ]
