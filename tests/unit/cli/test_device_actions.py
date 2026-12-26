"""CLI contracts not covered by the individual device command suites."""

import importlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner
from mobilerun_core import DeviceInfo, UnsupportedOperation

from mobilerun.cli.app import cli
from mobilerun.cli.devices.base import device as device_base
from mobilerun.cli.devices.group import device
from mobilerun.cli.devices.utils.connection import device as connection
from mobilerun.cli.devices.utils.prompts import pickers
from mobilerun.clients.local.login_store import LoginStore
from mobilerun.config.loader import ConfigLoader
from mobilerun.config.user_config import MobileConfig
from tests.support.devices import FakeDriver, fake_device

SECRET = "SECRET-MARKER-DO-NOT-PRINT"


@pytest.fixture
def core(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    connect = AsyncMock(side_effect=AssertionError("unexpected device attachment"))
    close = AsyncMock()
    driver = FakeDriver()
    local = SimpleNamespace()
    cloud_inventory = AsyncMock(side_effect=AssertionError("unexpected inventory"))
    inventory = AsyncMock(side_effect=AssertionError("unexpected inventory"))

    from tests.support.devices import inventory_rows

    async def get(collection, *args, **kwargs):
        try:
            phone = await connect(*args, **kwargs)
        except Exception:
            await close()
            raise
        original = phone.aclose

        async def release():
            await original()
            await close()

        monkeypatch.setattr(phone, "aclose", release)
        return phone

    monkeypatch.setattr("mobilerun_core.LocalDevices.get", get)
    monkeypatch.setattr("mobilerun_core.domains.CloudDevices.get", get)
    monkeypatch.setattr(
        "mobilerun_core.domains.CloudDevices.list", inventory_rows(cloud_inventory)
    )
    monkeypatch.setattr(
        "mobilerun.cli.devices.base.device.LocalSetup", lambda **kw: local
    )
    return SimpleNamespace(
        connect=connect,
        close=close,
        driver=driver,
        local=local,
        cloud=cloud_inventory,
        inventory=inventory,
    )


@pytest.mark.parametrize("verb", ["get", "set"])
@pytest.mark.parametrize("supported", [True, False], ids=["supported", "unsupported"])
def test_portal_clipboard_uses_core_capabilities(
    core: SimpleNamespace, verb: str, supported: bool
) -> None:
    action = f"{verb}_clipboard"
    if supported:
        core.driver.supported.add(action)
        core.driver.clipboard = "previous text"
    core.connect.side_effect = None
    core.connect.return_value = fake_device(driver=core.driver)
    args = [verb, "text"] if verb == "set" else [verb]
    result = CliRunner().invoke(
        device,
        ["input", "clipboard", *args, "--device", "http://portal.test", "--android"],
    )

    if supported:
        assert result.exit_code == 0, result.output
        assert result.stderr == ""
        assert core.driver.calls == [(action, tuple(args[1:]), {})]
        if verb == "get":
            assert result.stdout == "previous text\n"
        else:
            assert core.driver.clipboard == "text"
    else:
        assert result.exit_code == 1, result.output
        assert result.stdout == ""
        assert result.stderr.startswith(
            f"Error: {action!r} is not supported on backend="
        )
        assert "Traceback" not in result.output
        assert core.driver.calls == []
    core.connect.assert_awaited_once()
    core.close.assert_awaited_once()


def test_location_prompts_for_device_before_coordinates(
    monkeypatch: pytest.MonkeyPatch, core: SimpleNamespace
) -> None:
    order = []
    monkeypatch.setattr(
        connection,
        "discover_devices",
        AsyncMock(
            return_value=[
                DeviceInfo("emulator-5554", "local-android-adb", state="device"),
                DeviceInfo("emulator-5556", "local-android-adb", state="device"),
            ]
        ),
    )
    monkeypatch.setattr(device_base, "is_interactive", lambda: True)
    monkeypatch.setattr(pickers, "is_interactive", lambda: True)

    async def pick(label, choices) -> str:
        order.append("device")
        return choices[0].value

    async def text(label: str) -> str:
        core.connect.assert_awaited_once()
        order.append(label)
        return "1"

    monkeypatch.setattr(connection, "select_prompt_async", pick)
    monkeypatch.setattr(pickers, "text_prompt_async", text)
    phone = fake_device(driver=core.driver)
    # The operation itself is covered by the settings lane; this fake tests
    # how the CLI resolves the target and supplies prompted coordinates.
    set_location = AsyncMock()
    monkeypatch.setattr(phone, "set_location", set_location)
    core.connect.side_effect = None
    core.connect.return_value = phone

    result = CliRunner().invoke(device, ["settings", "location", "set", "--yes"])

    assert result.exit_code == 0, (result.output, result.exception)
    assert order == ["device", "Latitude", "Longitude"]
    assert core.connect.await_args.args == ("emulator-5554",)
    set_location.assert_awaited_once_with(1.0, 1.0)


def test_unsupported_connect_is_a_click_error(core: SimpleNamespace) -> None:
    core.connect.side_effect = UnsupportedOperation(
        verb="connect", backend="local-android-adb", reason="cannot connect\ntry again"
    )
    result = CliRunner().invoke(
        device, ["app", "open", "https://example.com", "--device", "emulator-5554"]
    )
    assert result.exit_code == 1
    assert result.stderr == (
        "Error: 'connect' is not supported on backend='local-android-adb': "
        "cannot connect try again\n"
    )
    core.close.assert_awaited_once()


@pytest.mark.parametrize("command", ["attach", "cloud-list"])
def test_unexpected_device_errors_show_details_only_in_debug(
    monkeypatch: pytest.MonkeyPatch, core: SimpleNamespace, command: str
) -> None:
    if command == "attach":
        boundary = core.connect
        args = ["device", "app", "open", "https://example.com", "serial"]
        expected = "unexpected failure"
    else:
        monkeypatch.setattr(LoginStore, "resolve_api_key", lambda self: "fake")
        boundary = core.cloud
        args = ["device", "list", "--cloud"]
        expected = "Error listing cloud devices"
    boundary.side_effect = RuntimeError(SECRET)

    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 1
    assert expected in result.stderr and "--debug" in result.stderr
    assert SECRET not in result.output
    debug = CliRunner().invoke(cli, ["--debug", *args])
    assert debug.exit_code == 1 and SECRET in debug.stderr
    assert boundary.await_count == 2


@pytest.mark.parametrize(
    "command,endpoint",
    [
        ("login", "request_code"),
        ("status", "fetch_session"),
    ],
)
def test_unexpected_auth_failures_do_not_print_values(
    monkeypatch: pytest.MonkeyPatch, command: str, endpoint: str
) -> None:
    module = importlib.import_module(f"mobilerun.cli.auth.{command}")
    fail = AsyncMock(side_effect=RuntimeError(SECRET))
    monkeypatch.setattr(module.DeviceAuthorization, endpoint, fail)
    if command == "status":
        monkeypatch.setattr(LoginStore, "load", lambda self: {"access_token": "fake"})
    result = CliRunner().invoke(cli, ["account", command])
    assert result.exit_code == 1, result.output
    assert SECRET not in result.output and "--debug" in result.output
    fail.assert_awaited_once()


@pytest.mark.parametrize(
    "name,endpoint,args",
    [
        ("set-default", "connect_android", ["host:5555", "--yes"]),
        ("ping", "ping_portal", ["serial"]),
        ("setup", "setup_portal", ["serial", "--yes"]),
    ],
)
def test_unexpected_local_failures_do_not_print_values(
    monkeypatch: pytest.MonkeyPatch,
    core: SimpleNamespace,
    name: str,
    endpoint: str,
    args: list[str],
) -> None:
    fail = AsyncMock(side_effect=RuntimeError(SECRET))
    setattr(core.local, endpoint, fail)
    if name == "set-default":
        from mobilerun.cli.devices import set_default

        monkeypatch.setattr(set_default, "discover_devices", AsyncMock(return_value=[]))
    elif name == "setup":
        setup = importlib.import_module("mobilerun.cli.devices.setup")
        monkeypatch.setattr(setup, "adb_missing", lambda: False)

    result = CliRunner().invoke(cli, ["device", name, *args])

    assert result.exit_code == 1, result.output
    assert SECRET not in result.output and "--debug" in result.output
    fail.assert_awaited_once()


def test_unexpected_mixed_inventory_failure_does_not_print_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mobilerun.cli.devices import list as listing

    fail = AsyncMock(side_effect=RuntimeError(SECRET))
    monkeypatch.setattr(listing, "discover_devices", fail)
    result = CliRunner().invoke(cli, ["device", "list"])
    assert result.exit_code == 1, result.output
    assert SECRET not in result.output and "--debug" in result.output
    fail.assert_awaited_once()


@pytest.mark.parametrize(
    "platform,backend,expected_backend",
    [
        ("ios", None, "local-ios-http"),
        ("android", None, "local-android-http"),
        ("ios", "visual-remote", "visual-remote"),
    ],
)
def test_saved_url_uses_configured_transport_without_discovery(
    monkeypatch: pytest.MonkeyPatch,
    core: SimpleNamespace,
    platform: str,
    backend: str | None,
    expected_backend: str,
) -> None:
    config = MobileConfig()
    config.device.serial = "http://localhost:8080"
    config.device.platform = platform
    config.device.control_backend = backend
    if platform == "android":
        config.device.auth_token = "test-portal-token"
    ConfigLoader.save(config)
    phone = fake_device(driver=core.driver)
    core.connect.side_effect = None
    core.connect.return_value = phone

    result = CliRunner().invoke(cli, ["device", "input", "press", "HOME"])

    assert result.exit_code == 0, result.output
    kwargs = {"id": config.device.serial, "backend": expected_backend}
    if backend == "visual-remote":
        core.connect.assert_awaited_once_with(
            config.device.serial, backend=expected_backend
        )
    else:
        core.connect.assert_awaited_once_with(token=config.device.auth_token, **kwargs)
    assert core.driver.calls == [("press_button", ("home",), {})]
    core.close.assert_awaited_once()
    core.inventory.assert_not_awaited()


@pytest.mark.parametrize(
    "args",
    [
        ["agent", "--help"],
        ["agent", "configure", "--help"],
        ["agent", "profiles", "--help"],
        ["agent", "profiles", "list", "--help"],
        ["agent", "providers", "--help"],
        ["agent", "run", "--help"],
    ],
)
def test_agent_management_help_follows_plugin_availability(args: list[str]) -> None:
    script = f"""
import sys
from click.testing import CliRunner
from mobilerun.addons.plugins import discover
from mobilerun.addons.settings import CLI_ENTRY_POINT_GROUP
from mobilerun.cli.app import cli
r = CliRunner().invoke(cli, {args!r})
if {args[:-1] in (["agent"], ["agent", "run"])} or "agent" in discover(CLI_ENTRY_POINT_GROUP):
    assert r.exit_code == 0, r.output
    assert {" ".join(args[:-1])!r} in r.output, r.output
    assert 'Commands' in r.output or 'Options' in r.output
else:
    assert r.exit_code != 0
    assert 'Install the mobilerun-agents add-on (see README: Agent tasks).' in r.output
    assert not any(m.startswith(('mobilerun.agents', 'mobilerun_agents')) for m in sys.modules)
    assert not any(m == 'llama_index' or m.startswith('llama_index.') for m in sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("kind", ["countries", "messages"])
def test_number_read_views_use_visual_language_and_keep_json(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    module = importlib.import_module("mobilerun.cli.phone_number")
    entry = (
        {"country": "US", "name": "United States", "in_stock": True, "plan_id": "plan"}
        if kind == "countries"
        else {
            "id": "sms-1",
            "peer_number": "+123",
            "body": "Hello",
            "status": "sent",
            "direction": "outbound",
            "occurred_at": "2026-11-20T10:00:00Z",
        }
    )
    model = SimpleNamespace(model_dump=lambda **kwargs: entry)
    value = (
        SimpleNamespace(data=SimpleNamespace(items=[model]))
        if kind == "countries"
        else [model]
    )
    monkeypatch.setattr(module.Numbers, kind, AsyncMock(return_value=value))
    args = ["number", kind] + (["number-1"] if kind == "messages" else [])
    human = CliRunner().invoke(cli, args)
    assert human.exit_code == 0, human.output
    assert ("Countries · 1" if kind == "countries" else "Messages · 1") in human.output
    assert "{" not in human.output
    machine = CliRunner().invoke(cli, [*args, "--json"])
    assert json.loads(machine.stdout) == [entry]


def test_workspace_upload_acknowledgements(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from mobilerun_core import AppIdentity

    from mobilerun.models import App

    module = importlib.import_module("mobilerun.cli.workspace")
    path = tmp_path / "app.apk"
    path.write_bytes(b"fake")
    monkeypatch.setattr(
        module.Workspace,
        "upload_file",
        AsyncMock(return_value=SimpleNamespace(id="file-1", name="app.apk")),
    )
    monkeypatch.setattr(
        module.Workspace,
        "upload_app",
        AsyncMock(return_value=App(AppIdentity("com.example"), "Example", "app-1")),
    )
    for group, label in [("files", "app.apk"), ("apps", "Example")]:
        args = ["workspace", group, "upload", str(path), "--yes"]
        human = CliRunner().invoke(cli, args)
        assert human.exit_code == 0, human.output
        assert f"✓ Uploaded {label}" in human.stdout
        machine = CliRunner().invoke(cli, [*args, "--json"])
        data = json.loads(machine.stdout)
        assert (data[0] if isinstance(data, list) else data)["status"] == "uploaded"
