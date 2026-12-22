"""Read-only Android inventory in device listings and pickers."""

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock

import click
import httpx
import pytest
from click.testing import CliRunner
from mobilerun_core import Device, DeviceInfo
from mobilerun_core.domains import CloudDevices
from mobilerun_sdk import AsyncMobilerun

from mobilerun.cli.app import cli
from mobilerun.cli.base.prompts import SelectChoice
from mobilerun.cli.devices import device
from mobilerun.cli.devices import set_default as connect
from mobilerun.cli.devices.base import device as device_base
from mobilerun.cli.devices.utils import approval


@pytest.fixture
def inventory(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    adb = AsyncMock(
        return_value=[
            DeviceInfo("off", "local-android-adb", "android", state="offline"),
            DeviceInfo("online", "local-android-adb", "android", state="device"),
            DeviceInfo("locked", "local-android-adb", "android", state="unauthorized"),
            DeviceInfo(
                "inventory-only-ready", "local-android-adb", "android", state="device"
            ),
            DeviceInfo(
                "https://user:secret@not-an-adb-target.test",
                "local-android-adb",
                "android",
                state="offline",
            ),
        ]
    )

    from tests.support.devices import inventory_rows

    monkeypatch.setattr("mobilerun_core.LocalDevices.list", inventory_rows(adb))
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
    inventory.return_value = inventory.return_value[:3]
    monkeypatch.setattr(device_base, "is_interactive", lambda: True)

    @click.command()
    @device_base.device_command
    async def show_target(device: Device) -> None:
        click.echo(device.id)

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


@pytest.mark.parametrize("strict", [False, True])
def test_cloud_list_shows_sdk_status_and_hint(inventory, monkeypatch, strict):
    transport = httpx.MockTransport(
        lambda _: httpx.Response(403, json={"private": "raw-body-canary"})
    )

    @asynccontextmanager
    async def open_client(**kwargs):
        async with AsyncMobilerun(
            api_key="fixture",
            base_url="https://sdk-fixture.invalid",
            http_client=httpx.AsyncClient(transport=transport),
        ) as sdk:
            yield sdk

    monkeypatch.setattr(
        "mobilerun.cli.devices.utils.connection.discovery.open_client", open_client
    )

    async def list_cloud_devices(collection):
        async for item in collection._devices.list():
            yield item

    monkeypatch.setattr(CloudDevices, "list", list_cloud_devices)
    result = CliRunner().invoke(
        cli, ["device", "list"] + (["--cloud"] if strict else [])
    )

    assert result.exit_code == int(strict), result.output
    assert (
        "Error listing cloud devices: Cloud request failed (HTTP 403)." in result.stderr
    )
    assert "check its permissions" in result.stderr
    assert "raw-body-canary" not in result.output


@pytest.mark.anyio
async def test_bad_portal_keeps_other_routes_and_adb(inventory, monkeypatch, capsys):
    from types import SimpleNamespace

    from mobilerun.cli.devices.utils.connection.discovery import discover_devices

    async def listing(self):
        for row in await inventory():
            yield SimpleNamespace(info=lambda row=row: row)
        yield SimpleNamespace(info=lambda: DeviceInfo("phone", "local-ios-http"))
        raise ValueError("private-canary")

    monkeypatch.setattr("mobilerun_core.LocalDevices.list", listing)
    devices = await discover_devices(cloud=False)
    assert [d.id for d in devices] == [
        "off",
        "online",
        "locked",
        "inventory-only-ready",
        "phone",
    ]
    warning = capsys.readouterr().err
    assert "Local inventory unavailable" in warning and "private-canary" not in warning


@pytest.mark.anyio
async def test_configured_portal_is_listed_once_without_lookup(inventory, monkeypatch):
    from mobilerun.cli.devices.utils.connection.device import pick_device

    monkeypatch.setenv("MOBILERUN_IOS_PORTAL_URL", "http://phone")
    inventory.return_value = [DeviceInfo("phone", "local-ios-http")]
    lookup = AsyncMock(side_effect=ValueError("unexpected duplicate lookup"))
    monkeypatch.setattr("mobilerun_core.LocalDevices.get", lookup)
    assert (await pick_device(None, "ios")).id == "phone"
    lookup.assert_not_awaited()
