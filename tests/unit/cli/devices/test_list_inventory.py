"""Read-only Android inventory in device listings and pickers."""

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import click
import pytest
from click.testing import CliRunner
from mobilerun_core import AsyncDevice, DeviceDescriptor

from mobilerun.cli.app import cli
from mobilerun.cli.base.prompts import SelectChoice
from mobilerun.cli.devices import device
from mobilerun.cli.devices import set_default as connect
from mobilerun.cli.devices.base import device as device_base
from mobilerun.cli.devices.base import selection
from mobilerun.cli.devices.utils import approval
from mobilerun.cli.devices.utils.connection import discovery
from mobilerun.clients.cloud.transport import client as cloud_transport


@pytest.fixture
def inventory(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    adb = AsyncMock(
        return_value=[
            DeviceDescriptor("off", "local-android-adb", "android", state="offline"),
            DeviceDescriptor("online", "local-android-adb", "android", state="device"),
            DeviceDescriptor(
                "locked", "local-android-adb", "android", state="unauthorized"
            ),
            DeviceDescriptor(
                "inventory-only-ready", "local-android-adb", "android", state="device"
            ),
            DeviceDescriptor(
                "https://user:secret@not-an-adb-target.test",
                "local-android-adb",
                "android",
                state="offline",
            ),
        ]
    )

    class FakeMobilerun:
        def __init__(self, **kwargs: object) -> None:
            self.local = SimpleNamespace(list_android_devices=adb)

        async def __aenter__(self) -> "FakeMobilerun":
            return self

        async def __aexit__(self, *exc: object) -> None:
            pass

        async def connect(self, serial: str, **kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(device_id=serial)

        async def list_devices(
            self, *, scope: str, ready_only: bool = True
        ) -> list[SimpleNamespace]:
            await adb()
            assert scope == "local"
            return [
                SimpleNamespace(
                    info=lambda: DeviceDescriptor(
                        "online", "local-android-adb", "android", state="device"
                    )
                ),
                SimpleNamespace(
                    info=lambda: DeviceDescriptor(
                        "https://user:secret@portal.test", "local-ios-http", "ios"
                    )
                ),
            ]

    monkeypatch.setattr(selection, "AsyncMobilerun", FakeMobilerun)

    monkeypatch.setattr(cloud_transport, "CoreMobilerun", FakeMobilerun)
    monkeypatch.setattr(discovery.LoginStore, "resolve_api_key", lambda self: None)
    monkeypatch.setattr(
        approval,
        "confirm_prompt_async",
        AsyncMock(side_effect=AssertionError("unexpected approval prompt")),
    )
    return adb


@pytest.mark.parametrize("args", [[], ["--json"]])
def test_device_list_includes_non_ready_android(
    inventory: AsyncMock, args: list[str]
) -> None:
    result = CliRunner().invoke(device, ["list", *args])
    assert result.exit_code == 0, result.output
    inventory.assert_awaited_once_with()
    expected = {
        "off": "offline",
        "online": "device",
        "locked": "unauthorized",
        "inventory-only-ready": "device",
    }
    if args:
        assert {
            row["id"]: row["state"] for row in json.loads(result.stdout)
        } == expected
    else:
        for serial, state in expected.items():
            assert f"{serial} {state}" in " ".join(result.stdout.split())
    assert "secret" not in result.output


def test_connect_picker_labels_non_ready_android(
    inventory: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def select(label: str, choices: list[SelectChoice]) -> str:
        for choice in choices:
            print(choice.label)
        return "online"

    monkeypatch.setattr(connect, "is_interactive", lambda: True)
    monkeypatch.setattr(connect, "select_prompt", select)
    result = CliRunner().invoke(device, ["set-default"])
    assert result.exit_code == 0, result.output
    inventory.assert_awaited_once_with()
    assert "off [offline] local (not ready)" in result.output
    assert "locked [unauthorized] local (not ready)" in result.output
    assert "Connected online (default device)" in result.output
    assert "secret" not in result.output


def test_command_without_target_does_not_auto_select_non_ready_android(
    inventory: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(device_base, "is_interactive", lambda: True)

    @click.command()
    @device_base.device_command
    async def show_target(device: AsyncDevice) -> None:
        click.echo(device.device_id)

    result = CliRunner().invoke(show_target, ["--android"])
    assert result.exit_code == 0, result.output
    assert "Using online" in result.stderr
    assert result.stdout.strip() == "online"


def test_list_explains_missing_adb(inventory: AsyncMock, monkeypatch) -> None:
    monkeypatch.setattr("shutil.which", lambda name: None)
    inventory.side_effect = RuntimeError("adb not on PATH")
    result = CliRunner().invoke(device, ["list"])
    assert "`adb` not found on PATH" in result.output


def test_list_points_to_installed_sdk_adb(
    inventory: AsyncMock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adb = tmp_path / "platform-tools" / "adb"
    adb.parent.mkdir()
    adb.touch()
    monkeypatch.setenv("ANDROID_HOME", str(tmp_path))
    monkeypatch.setattr("shutil.which", lambda name: None)
    inventory.side_effect = RuntimeError("adb not on PATH")
    result = CliRunner().invoke(device, ["list"])
    assert str(adb) in result.output


def test_list_explains_other_inventory_failure(
    inventory: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/adb")
    inventory.side_effect = TimeoutError("inventory broke")
    result = CliRunner().invoke(device, ["list"])
    assert "inventory broke" in result.output


def test_list_debug_logs_exception(
    inventory: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib

    records: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(self.format(record))

    monkeypatch.setattr(
        importlib.import_module("mobilerun.cli.app"), "_log_handler", Capture()
    )
    inventory.side_effect = TimeoutError("inventory broke")
    CliRunner().invoke(cli, ["--debug", "device", "list"])
    assert any("TimeoutError: inventory broke" in record for record in records)
