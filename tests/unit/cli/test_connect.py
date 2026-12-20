"""Device command parsing, config persistence, and migration examples."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml
from click.testing import CliRunner
from mobilerun_core import DeviceInfo, SetupResult

from mobilerun.cli.devices import (
    device,
)
from mobilerun.cli.devices import (
    set_default as connect,
)
from mobilerun.cli.devices import (
    unset_default as disconnect,
)
from mobilerun.cli.devices.base import device as device_base
from mobilerun.cli.devices.utils import approval
from mobilerun.cli.devices.utils.connection import device as connection
from mobilerun.clients.cloud.transport import client as cloud_transport
from mobilerun.config.loader import ConfigLoader
from mobilerun.config.migrations import CURRENT_VERSION
from tests.support.paths import REPO_ROOT

CLOUD = "11111111-1111-1111-1111-111111111111"


def test_default_commands_replace_old_names():
    runner = CliRunner()
    result = runner.invoke(device, ["--help"])
    assert (
        result.exit_code == 0
        and "set-default" in result.output
        and "unset-default" in result.output
    )
    assert runner.invoke(device, ["connect", "--help"]).exit_code != 0
    assert runner.invoke(device, ["disconnect", "--help"]).exit_code != 0


@pytest.fixture(autouse=True)
def core(monkeypatch):
    class Factory:
        def __init__(self, *, hitl_gate, **kwargs):
            self.gate = hitl_gate
            gates.append(hitl_gate)
            self.local = self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def connect_android(self, address):
            await self.gate("local.connect_android", {"serial": address})
            return await connect_android(address)

        async def disconnect_android(self, address):
            await self.gate("local.disconnect_android", {"serial": address})
            return await disconnect_android(address)

        async def discover_ios(self):
            return "http://ios.test"

        async def connect(self, *args, **kwargs):
            return await attach(*args, **kwargs)

        async def list_devices(self, **kwargs):
            return await inventory(**kwargs)

        async def list_cloud_devices(self):
            return await cloud_inventory()

    gates = []
    connect_android = AsyncMock(side_effect=AssertionError("unexpected ADB connect"))
    disconnect_android = AsyncMock(
        side_effect=AssertionError("unexpected ADB disconnect")
    )
    attach = AsyncMock(
        return_value=SimpleNamespace(id="phone", tap=AsyncMock(), aclose=AsyncMock())
    )
    inventory = AsyncMock(return_value=[])
    cloud_inventory = AsyncMock(return_value=[])
    monkeypatch.setattr("mobilerun.cli.devices.base.device.LocalSetup", Factory)
    monkeypatch.setattr("mobilerun_core.LocalDevices.get", attach)
    monkeypatch.setattr("mobilerun_core.domains.CloudDevices.get", attach)
    from tests.support.devices import inventory_rows

    monkeypatch.setattr(
        "mobilerun_core.domains.CloudDevices.list", inventory_rows(cloud_inventory)
    )
    monkeypatch.setattr("mobilerun_core.LocalDevices.list", inventory_rows(inventory))
    return SimpleNamespace(
        connect=connect_android,
        disconnect=disconnect_android,
        attach=attach,
        gates=gates,
        inventory=inventory,
        cloud_inventory=cloud_inventory,
    )


def test_connect_discovered_sets_default(monkeypatch, core):
    monkeypatch.setattr(
        connect,
        "discover_devices",
        AsyncMock(return_value=[DeviceInfo("usb", "local-android-adb", "android")]),
    )
    saved = []
    monkeypatch.setattr(
        connect, "save_default_device", lambda target, **kw: saved.append(target)
    )
    result = CliRunner().invoke(device, ["set-default", "usb"])
    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == "✓ Connected usb (default device)"
    assert saved == ["usb"]
    core.connect.assert_not_awaited()


def test_connect_picker_add_address(monkeypatch, core):
    monkeypatch.setattr(connect, "is_interactive", lambda: True)
    monkeypatch.setattr(connect, "discover_devices", AsyncMock(return_value=[]))
    labels = []

    async def select(message, choices):
        labels.extend(c.label for c in choices)
        return "__add_address__"

    monkeypatch.setattr(connect, "select_prompt", select)
    monkeypatch.setattr(connect, "text_prompt", AsyncMock(return_value="192.168.1.2"))
    core.connect.side_effect = None
    core.connect.return_value = SetupResult(
        True,
        "192.168.1.2:5555",
        "connect_android",
        {"transport_serial": "192.168.1.2:7777"},
    )
    prompt = AsyncMock(return_value=True)
    monkeypatch.setattr(approval, "is_interactive", lambda: True)
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)
    saved = []
    monkeypatch.setattr(
        connect, "save_default_device", lambda target, **kw: saved.append(target)
    )
    result = CliRunner().invoke(device, ["set-default"])
    assert result.exit_code == 0, result.output
    assert labels[-1] == "Add device by address (host:port)…"
    assert saved == ["192.168.1.2:7777"]
    prompt.assert_awaited_once_with("Approve local connect android?", default=False)
    assert "✓ Connected 192.168.1.2:7777 (default device)" in result.stdout


def test_connect_without_target_noninteractive(monkeypatch):
    monkeypatch.setattr(connect, "is_interactive", lambda: False)
    result = CliRunner().invoke(device, ["set-default"])
    assert result.exit_code == 1
    assert "Pass a device id or host:port." in result.output


def test_disconnect_default_tcp(monkeypatch, core):
    monkeypatch.setattr(
        disconnect.ConfigLoader,
        "load",
        lambda path: SimpleNamespace(device=SimpleNamespace(serial="1.2.3.4:5555")),
    )
    core.disconnect.side_effect = None
    core.disconnect.return_value = SetupResult(
        True, "1.2.3.4:5555", "disconnect_android"
    )
    saved = []
    monkeypatch.setattr(
        disconnect, "save_default_device", lambda target, **kw: saved.append(target)
    )
    result = CliRunner().invoke(device, ["unset-default", "--yes"])
    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == "✓ Disconnected 1.2.3.4:5555"
    assert saved == [None]
    core.disconnect.assert_awaited_once_with("1.2.3.4:5555")


@pytest.mark.parametrize("via_flag", [False, True], ids=["env", "flag"])
def test_connect_disconnect_preserve_config(monkeypatch, tmp_path, via_flag):
    default = ConfigLoader.get_user_config_path()
    ConfigLoader.load()
    before = default.read_bytes()
    path = tmp_path / "alternate.yaml"
    path.write_text(
        f"_version: {CURRENT_VERSION}\ndevice:\n  serial: old\n  use_tcp: true\ncustom: retained\n"
    )
    args = ["--config", str(path)] if via_flag else []
    monkeypatch.setenv("MOBILERUN_CONFIG", str(default if via_flag else path))
    monkeypatch.setattr(
        connect,
        "discover_devices",
        AsyncMock(return_value=[DeviceInfo("usb", "local-android-adb", "android")]),
    )
    runner = CliRunner()
    result = runner.invoke(device, ["set-default", "usb", *args])
    assert result.exit_code == 0, result.output
    data = yaml.safe_load(path.read_text())
    assert data["device"]["serial"] == "usb" and data["device"]["use_tcp"] is True
    assert data["custom"] == "retained"
    result = runner.invoke(device, ["unset-default", *args])
    assert result.exit_code == 0, result.output
    data = yaml.safe_load(path.read_text())
    assert data["device"].get("serial") is None and data["device"]["use_tcp"]
    assert data["custom"] == "retained"
    assert default.read_bytes() == before


def test_connect_unreachable_does_not_save(monkeypatch, core):
    monkeypatch.setattr(connect, "discover_devices", AsyncMock(return_value=[]))
    core.connect.side_effect = None
    core.connect.return_value = SetupResult(False, "host:5555", "connect_android")
    saved = []
    monkeypatch.setattr(
        connect, "save_default_device", lambda target, **kw: saved.append(target)
    )
    result = CliRunner().invoke(device, ["set-default", "host:5555", "--yes"])
    assert result.exit_code == 1
    assert "Failed to connect to host:5555" in result.output
    assert saved == []


def test_disconnect_specific_other_tcp_keeps_default(monkeypatch, core):
    monkeypatch.setattr(
        disconnect.ConfigLoader,
        "load",
        lambda path: SimpleNamespace(device=SimpleNamespace(serial="usb")),
    )
    core.disconnect.side_effect = None
    core.disconnect.return_value = SetupResult(True, "host:5555", "disconnect_android")
    saved = []
    monkeypatch.setattr(
        disconnect, "save_default_device", lambda target, **kw: saved.append(target)
    )
    result = CliRunner().invoke(device, ["unset-default", "host:5555", "--yes"])
    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == "✓ Disconnected host:5555"
    assert saved == []


def test_disconnect_no_default(monkeypatch):
    monkeypatch.setattr(
        disconnect.ConfigLoader,
        "load",
        lambda path: SimpleNamespace(device=SimpleNamespace(serial=None)),
    )
    result = CliRunner().invoke(device, ["unset-default"])
    assert result.exit_code == 0
    assert result.stdout.strip() == "No default device."


def test_connect_picker_selects_discovered_device(monkeypatch):
    monkeypatch.setattr(connect, "is_interactive", lambda: True)
    monkeypatch.setattr(
        connect,
        "discover_devices",
        AsyncMock(return_value=[DeviceInfo("usb", "local-android-adb", "android")]),
    )
    monkeypatch.setattr(connect, "select_prompt", AsyncMock(return_value="usb"))
    saved = []
    monkeypatch.setattr(
        connect, "save_default_device", lambda target, **kw: saved.append(target)
    )
    result = CliRunner().invoke(device, ["set-default"])
    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == "✓ Connected usb (default device)"
    assert saved == ["usb"]


def test_disconnect_failure_does_not_clear_default(monkeypatch, core):
    monkeypatch.setattr(
        disconnect.ConfigLoader,
        "load",
        lambda path: SimpleNamespace(device=SimpleNamespace(serial="host:5555")),
    )
    core.disconnect.side_effect = OSError("offline")
    saved = []
    monkeypatch.setattr(
        disconnect, "save_default_device", lambda target, **kw: saved.append(target)
    )
    result = CliRunner().invoke(device, ["unset-default", "--yes"])
    assert result.exit_code == 1
    assert "--debug" in result.output and "offline" not in result.output
    assert saved == []


@pytest.mark.parametrize(
    "command,operation_name",
    [("set-default", "connect"), ("unset-default", "disconnect")],
)
def test_network_address_requires_approval_before_mutating(
    monkeypatch, core, command, operation_name
):
    address = "localhost:5555"
    monkeypatch.setattr(connect, "discover_devices", AsyncMock(return_value=[]))
    monkeypatch.setattr(approval, "is_interactive", lambda: False)
    operation = getattr(core, operation_name)

    async def run(target):
        return SetupResult(True, target, f"{command}_android")

    operation.side_effect = run
    refused = CliRunner().invoke(device, [command, address])
    assert refused.exit_code == 1
    assert "pass --yes" in refused.output
    operation.assert_not_awaited()
    result = CliRunner().invoke(device, [command, address, "--yes"])
    assert result.exit_code == 0, result.output
    operation.assert_awaited_once_with(address)


@pytest.mark.parametrize(
    "kind,expected", [("ios", "http://ios.test"), ("android", "usb"), ("cloud", CLOUD)]
)
def test_interactive_discovery_honors_kind(monkeypatch, core, kind, expected):
    backend = {
        "ios": "local-ios-http",
        "android": "local-android-adb",
        "cloud": "cloud",
    }[kind]
    record = DeviceInfo(
        expected, backend, state="device" if kind == "android" else None
    )
    if kind == "cloud":
        core.cloud_inventory.return_value = [record]
    else:
        core.inventory.return_value = [record]
    if kind == "ios":
        adb = DeviceInfo("usb", "local-android-adb", "android", state="device")
        core.inventory.return_value.insert(0, adb)
        monkeypatch.setenv("ANDROID_SERIAL", "usb")
    monkeypatch.setattr(device_base, "is_interactive", lambda: True)
    monkeypatch.setattr(
        cloud_transport.LoginStore, "resolve_api_key", lambda self: "test-key"
    )
    monkeypatch.setattr(
        connection,
        "select_prompt_async",
        AsyncMock(side_effect=AssertionError("unexpected picker")),
    )
    result = CliRunner().invoke(device, ["input", "tap", "10", "20", f"--{kind}"])
    assert result.exit_code == 0, result.output
    if kind == "ios":
        # Core rediscovers the configured endpoint rather than dialing a public URL.
        assert core.attach.await_args.kwargs["id"] is None
    else:
        assert core.attach.await_args.args == (expected,)
    if kind == "cloud":
        core.attach.assert_awaited_once_with(expected)
    else:
        assert core.attach.await_args.kwargs["backend"] == backend


def test_remote_does_not_fall_back_to_adb(monkeypatch, core):
    monkeypatch.setattr(device_base, "is_interactive", lambda: True)
    result = CliRunner().invoke(device, ["input", "tap", "10", "20", "--remote"])
    assert result.exit_code == 2
    assert "Pass a URL" in result.output
    core.inventory.assert_not_awaited()
    core.attach.assert_not_awaited()


def test_picker_does_not_persist_a_default(monkeypatch, tmp_path, core):
    alternate = tmp_path / "alternate.yaml"
    alternate.write_text(f"_version: {CURRENT_VERSION}\ndevice: {{}}\n")
    default = ConfigLoader.get_user_config_path()
    assert default.is_relative_to(tmp_path)
    ConfigLoader.load(None)
    before = default.read_bytes()
    monkeypatch.setattr(device_base, "is_interactive", lambda: True)
    monkeypatch.setattr(connection, "select_prompt_async", AsyncMock(return_value="1"))
    core.inventory.return_value = [
        DeviceInfo(serial, "local-android-adb", "android", state="device")
        for serial in ("usb-a", "usb-b")
    ]
    result = CliRunner().invoke(
        device, ["input", "tap", "10", "20", "--config", str(alternate)]
    )
    assert result.exit_code == 0, result.output
    assert default.read_bytes() == before
    assert yaml.safe_load(alternate.read_text())["device"] == {}
    assert core.attach.await_args.args == ("usb-b",)


def test_documented_flat_command_replacements():
    readme = (REPO_ROOT / "mobilerun/cli/devices/README.md").read_text()
    for old, group, new in [
        ("screenshot", "screen", "screenshot"),
        ("ui", "screen", "ui"),
        *(
            (cmd, "input", cmd)
            for cmd in ("tap", "swipe", "long-press", "type", "press")
        ),
        ("apps", "app", "list"),
        ("start", "app", "start"),
    ]:
        assert CliRunner().invoke(device, [old, "--help"]).exit_code == 2
        assert CliRunner().invoke(device, [group, new, "--help"]).exit_code == 0
        assert f"`device {old}` | `device {group} {new}`" in readme
