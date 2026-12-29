"""Device selection and lifetime through Click and a fake core owner."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import click
import pytest
from click.testing import CliRunner
from mobilerun_core import (
    Device,
    DeviceInfo,
    LocalDevices,
    LocalSetup,
)

from mobilerun.cli.devices.base import selection
from mobilerun.cli.devices.utils.connection import device as connection
from mobilerun.cli.devices.utils.connection.default import save_default_device
from mobilerun.clients.cloud.transport import client as cloud_transport
from mobilerun.config.loader import ConfigLoader
from mobilerun.config.user_config import DeviceConfig, MobileConfig


@pytest.fixture
def core(monkeypatch):
    events = []
    phone = SimpleNamespace(id="chosen", aclose=AsyncMock())
    owner = SimpleNamespace(
        connect=AsyncMock(return_value=phone),
        list_devices=AsyncMock(),
        cloud_device=lambda device_id: SimpleNamespace(device_id=device_id),
    )

    class Factory:
        def __init__(self, **kwargs):
            owner.options = kwargs

        async def __aenter__(self):
            events.append("enter")
            return owner

        async def __aexit__(self, *exc):
            events.append("close")

    from tests.support.devices import inventory_rows

    monkeypatch.setattr(
        "mobilerun_core.domains.CloudDevices.list",
        inventory_rows(AsyncMock(return_value=[])),
    )
    monkeypatch.setattr(selection, "cloud_client", Factory)
    monkeypatch.setattr(LocalDevices, "get", owner.connect)

    async def inventory(self):
        for item in await owner.list_devices():
            yield item

    monkeypatch.setattr(LocalDevices, "list", inventory)
    return owner, events


@pytest.mark.parametrize(
    "args,environment,expected",
    [
        (["arg"], "env", "arg"),
        (["--device", "flag"], "env", "flag"),
        ([], "env", "env"),
        ([], None, "saved"),
    ],
)
def test_selection_precedence_without_discovery(core, args, environment, expected):
    from mobilerun.cli.devices.base.device import device_command

    owner, events = core
    save_default_device("saved")

    @click.command()
    @device_command
    async def show(device: Device):
        events.append(device.id)

    result = CliRunner().invoke(show, args, env={"ANDROID_SERIAL": environment})
    assert result.exit_code == 0, result.exception
    assert owner.connect.await_args.args == (expected,)
    owner.list_devices.assert_not_awaited()
    assert events == (
        ["chosen"] if environment and not args else ["enter", "chosen", "close"]
    )
    owner.connect.return_value.aclose.assert_awaited_once()


def test_noninteractive_without_target_does_not_discover(core):
    from mobilerun.cli.devices.base.device import device_command

    owner, events = core

    @click.command()
    @device_command
    async def show(device: Device):
        pytest.fail("command ran without a device")

    result = CliRunner().invoke(show, [])
    assert result.exit_code == 2
    assert "--device" in result.output
    owner.list_devices.assert_not_awaited()
    assert events == []


@pytest.mark.parametrize("saved", [False, True], ids=["explicit", "saved"])
def test_android_serial_applies_config_through_core_route(monkeypatch, saved):
    from mobilerun.cli.devices.base.device import device_command

    serial = "usb-test"
    ConfigLoader.save(
        MobileConfig(
            device=DeviceConfig(
                serial=serial if saved else None, portal_mode="disabled", use_tcp=True
            )
        )
    )
    get = AsyncMock(return_value=SimpleNamespace(id=serial, aclose=AsyncMock()))
    monkeypatch.setattr(LocalDevices, "get", get)

    @click.command()
    @device_command
    async def show(device: Device):
        click.echo(device.id)

    result = CliRunner().invoke(show, [] if saved else [serial])
    assert result.exit_code == 0, result.exception
    assert result.stdout == f"{serial}\n"
    get.assert_awaited_once_with(
        serial, backend="local-android-adb", portal_mode="disabled", use_tcp=True
    )


@pytest.mark.parametrize("cancel", [False, True])
def test_picker_shows_origin_and_runs_before_command_prompt(core, monkeypatch, cancel):
    from mobilerun.cli.devices.base import device

    owner, events = core
    url = "https://name:password@phone.test/private?token=secret"
    owner.list_devices.return_value = [
        SimpleNamespace(info=lambda: DeviceInfo(url, "local-ios-http", "ios")),
        SimpleNamespace(
            info=lambda: DeviceInfo(
                "serial", "local-android-adb", "android", state="device"
            )
        ),
    ]

    async def pick(message, choices):
        assert choices[0].label == "https://phone.test (local-ios-http)"
        assert choices[0].value == "0"
        events.append("pick")
        return None if cancel else choices[0].value

    monkeypatch.setattr(device, "is_interactive", lambda: True)
    monkeypatch.setattr(connection, "select_prompt_async", pick)

    @click.command()
    @device.device_command
    async def show(device: Device):
        events.append("command prompt")

    result = CliRunner().invoke(show, [])
    assert result.exit_code == 0, result.exception
    owner.list_devices.assert_awaited_once()
    if cancel:
        owner.connect.assert_not_awaited()
        assert events == ["enter", "pick", "close"]
        return
    owner.connect.assert_awaited_once_with(
        backend="local-ios-http", id=None, token=None
    )
    assert events == ["enter", "pick", "command prompt", "close"]


def test_cloud_command_uses_management_handle_without_connecting(core, monkeypatch):
    from mobilerun.cli.devices.base.device import cloud_command

    monkeypatch.setattr(
        cloud_transport.LoginStore, "resolve_api_key", lambda self: "test-only"
    )
    owner, events = core

    @click.command()
    @cloud_command
    async def status(client, device_id, approve):
        assert client is owner
        click.echo(device_id)

    result = CliRunner().invoke(status, ["cloud-id", "--base-url", "https://api.test"])
    assert result.exit_code == 0, result.exception
    assert result.stdout == "cloud-id\n"
    assert owner.options["base_url"] == "https://api.test"
    owner.connect.assert_not_awaited()
    assert events == ["enter", "close"]


def test_run_command_does_not_discover_or_connect(core):
    from mobilerun.cli.devices.base.device import run_command

    owner, events = core

    @click.command()
    @run_command
    async def setup(local: LocalSetup, base_url):
        assert isinstance(local, LocalSetup)
        events.append("setup")

    result = CliRunner().invoke(setup, [])
    assert result.exit_code == 0, result.exception
    owner.connect.assert_not_awaited()
    owner.list_devices.assert_not_awaited()
    assert events == ["setup"]


@pytest.fixture
def connected(core, monkeypatch):
    from unittest.mock import Mock

    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    owner, _ = core
    phone = owner.connect.return_value
    phone.info = Mock(return_value=DeviceInfo("private", "local-ios-http", "iOS"))
    capture = Mock()
    monkeypatch.setattr(connection, "capture", capture)
    return phone, capture


def test_daily_connection(connected, monkeypatch):
    from datetime import UTC, datetime
    from unittest.mock import Mock, call

    phone, capture = connected
    clock = Mock()
    monkeypatch.setattr("mobilerun.telemetry.daily.datetime", clock)
    clock.now.return_value = datetime(2026, 1, 1, 23, 59, tzinfo=UTC)
    args = (None, "private", "ios", DeviceConfig(), None)
    assert asyncio.run(connection.connect_device(*args)) is phone
    assert asyncio.run(connection.connect_device(*args)) is phone
    clock.now.assert_called_with(UTC)
    clock.now.return_value = datetime(2026, 1, 2, tzinfo=UTC)
    phone.info.return_value = SimpleNamespace(platform="private", backend="private")
    assert asyncio.run(connection.connect_device(*args)) is phone
    assert capture.call_args_list == [
        call("cli_device_connected", {"platform": "ios", "backend": "local-ios-http"}),
        call("cli_device_connected", {"platform": "unknown", "backend": None}),
    ]


def test_connection_opt_out_skips_files(connected, monkeypatch, tmp_path):
    phone, capture = connected
    monkeypatch.setenv("DO_NOT_TRACK", "1")
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path / "unused"))
    assert (
        asyncio.run(connection.connect_device(None, "id", "ios", DeviceConfig(), None))
        is phone
    )
    assert not (tmp_path / "unused").exists()
    capture.assert_not_called()


def test_connection_survives_day_file_errors(connected, tmp_path):
    from filelock import FileLock

    phone, capture = connected
    path = tmp_path / "config" / "cli_device_connected.day"
    path.parent.mkdir(exist_ok=True)
    args = (None, "id", "ios", DeviceConfig(), None)
    with FileLock(str(path) + ".lock", timeout=0):
        assert asyncio.run(connection.connect_device(*args)) is phone
    path.mkdir()
    assert asyncio.run(connection.connect_device(*args)) is phone
    capture.assert_not_called()
