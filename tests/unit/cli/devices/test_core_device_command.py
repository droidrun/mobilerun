"""Device selection and lifetime through Click and a fake core owner."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import click
import pytest
from click.testing import CliRunner
from mobilerun_core import (
    AsyncDevice,
    AsyncMobilerun,
    CloudDeviceHandle,
    DeviceDescriptor,
)

from mobilerun.cli.devices.base import selection
from mobilerun.cli.utils.connection import device as connection
from mobilerun.cli.utils.connection.default import save_default_device
from mobilerun.clients.cloud.transport import client as cloud_transport
from mobilerun.config.loader import ConfigLoader
from mobilerun.config.user_config import DeviceConfig, MobileConfig
from tests.support.async_listing import listing_mock
from tests.support.devices import FakeDriver


@pytest.fixture
def core(no_cloud_login, monkeypatch):
    events = []
    phone = SimpleNamespace(device_id="chosen")
    owner = SimpleNamespace(
        connect=AsyncMock(return_value=phone),
        devices=SimpleNamespace(
            list=listing_mock(),
            list_cloud=AsyncMock(return_value=[]),
            get_cloud=Mock(
                side_effect=lambda device_id: SimpleNamespace(device_id=device_id)
            ),
        ),
    )
    owner.devices.connect = owner.connect

    class Factory:
        def __init__(self, **kwargs):
            owner.options = kwargs

        async def __aenter__(self):
            events.append("enter")
            return owner

        async def __aexit__(self, *exc):
            events.append("close")

    monkeypatch.setattr(selection, "AsyncMobilerun", Factory)

    monkeypatch.setattr(cloud_transport, "CoreMobilerun", Factory)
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
    async def show(device: AsyncDevice):
        events.append(device.device_id)

    result = CliRunner().invoke(show, args, env={"ANDROID_SERIAL": environment})
    assert result.exit_code == 0, result.exception
    assert owner.connect.await_args.args == (expected,)
    owner.devices.list.assert_not_called()
    assert events == ["enter", "chosen", "close"]


def test_noninteractive_without_target_does_not_discover(core):
    from mobilerun.cli.devices.base.device import device_command

    owner, events = core

    @click.command()
    @device_command
    async def show(device: AsyncDevice):
        pytest.fail("command ran without a device")

    result = CliRunner().invoke(show, [])
    assert result.exit_code == 2
    assert "--device" in result.output
    owner.devices.list.assert_not_called()
    assert events == []


def test_json_device_picker_writes_to_stderr(core, monkeypatch):
    import json

    from mobilerun.cli.devices.base import device as commands

    async def pick(*args):
        print("device picker")
        return SimpleNamespace(id="chosen", backend=None)

    monkeypatch.setattr(commands, "is_interactive", lambda: True)
    monkeypatch.setattr(commands, "pick_device", pick)

    @click.command()
    @click.option("--json", "as_json", is_flag=True)
    @commands.cloud_command
    async def show(device, as_json):
        click.echo(json.dumps({"device": device.device_id}))

    result = CliRunner().invoke(show, ["--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"device": "chosen"}
    assert "device picker" in result.stderr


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
    opened = []

    class AndroidTransport(FakeDriver):
        def __init__(self, *, serial, portal_mode, use_tcp):
            super().__init__(device_id=serial)
            opened.append((serial, portal_mode, use_tcp))

        async def connect(self):
            pass

    monkeypatch.setattr(
        "mobilerun_core.detect.adb_serial_present", lambda target: target == serial
    )
    monkeypatch.setattr(
        "mobilerun_core.devices.namespace.local_module",
        lambda: SimpleNamespace(AndroidDriver=AndroidTransport),
    )

    @click.command()
    @device_command
    async def show(device: AsyncDevice):
        click.echo(device.device_id)

    result = CliRunner().invoke(show, [] if saved else [serial])
    assert result.exit_code == 0, result.exception
    assert result.stdout == f"{serial}\n"
    assert opened == [(serial, "disabled", True)]


@pytest.mark.parametrize("cancel", [False, True])
def test_picker_shows_origin_and_runs_before_command_prompt(core, monkeypatch, cancel):
    from mobilerun.cli.devices.base import device

    owner, events = core
    url = "https://name:password@phone.test/private?token=secret"
    owner.devices.list.return_value = [
        SimpleNamespace(info=lambda: DeviceDescriptor(url, "local-ios-http", "ios")),
        SimpleNamespace(
            info=lambda: DeviceDescriptor(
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
    async def show(device: AsyncDevice, run: AsyncMobilerun):
        assert run is owner
        events.append("command prompt")

    result = CliRunner().invoke(show, [])
    assert result.exit_code == 0, result.exception
    owner.devices.list.assert_called_once_with(scope="local")
    if cancel:
        owner.connect.assert_not_awaited()
        assert events == ["enter", "pick", "close"]
        return
    owner.connect.assert_awaited_once_with(
        backend="local-ios-http", url=None, token=None
    )
    assert events == ["enter", "pick", "command prompt", "close"]


def test_cloud_command_uses_management_handle_without_connecting(
    core, fake_cloud_login, monkeypatch
):
    from mobilerun.cli.devices.base.device import cloud_command

    owner, events = core

    @click.command()
    @cloud_command
    async def status(device: CloudDeviceHandle):
        click.echo(device.device_id)

    result = CliRunner().invoke(status, ["cloud-id", "--base-url", "https://api.test"])
    assert result.exit_code == 0, result.exception
    assert result.stdout == "cloud-id\n"
    assert owner.options["base_url"] == "https://api.test"
    owner.devices.get_cloud.assert_called_once_with("cloud-id")
    owner.connect.assert_not_awaited()
    assert events == ["enter", "close"]


def test_run_command_does_not_discover_or_connect(core):
    from mobilerun.cli.devices.base.device import run_command

    owner, events = core

    @click.command()
    @run_command
    async def setup(run: AsyncMobilerun):
        assert run is owner
        events.append("setup")

    result = CliRunner().invoke(setup, [])
    assert result.exit_code == 0, result.exception
    owner.connect.assert_not_awaited()
    owner.devices.list.assert_not_called()
    assert events == ["enter", "setup", "close"]
