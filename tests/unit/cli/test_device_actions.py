"""CLI contracts not covered by the individual device command suites."""

import importlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner
from mobilerun_core import AsyncDevice, DeviceDescriptor, UnsupportedOperation

from mobilerun.cli.app import cli
from mobilerun.cli.devices.base import device as device_base
from mobilerun.cli.devices.base import selection
from mobilerun.cli.devices.group import device
from mobilerun.cli.utils.connection import device as connection
from mobilerun.cli.utils.prompts import pickers
from mobilerun.clients.cloud.transport import client as cloud_transport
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

    class Factory:
        def __init__(self, **kwargs: object) -> None:
            self.local = local
            self.devices = SimpleNamespace(list_cloud=cloud_inventory, list=inventory)

        async def __aenter__(self) -> "Factory":
            return self

        async def __aexit__(self, *args: object) -> None:
            await close()

        async def connect(self, *args: object, **kwargs: object) -> AsyncDevice:
            return await connect(*args, **kwargs)

    monkeypatch.setattr(selection, "AsyncMobilerun", Factory)

    monkeypatch.setattr(cloud_transport, "CoreMobilerun", Factory)
    return SimpleNamespace(
        connect=connect,
        close=close,
        driver=driver,
        local=local,
        cloud=cloud_inventory,
        inventory=inventory,
    )


def test_location_prompts_for_device_before_coordinates(
    monkeypatch: pytest.MonkeyPatch, core: SimpleNamespace
) -> None:
    order = []
    monkeypatch.setattr(
        connection,
        "discover_devices",
        AsyncMock(
            return_value=[
                DeviceDescriptor("emulator-5554", "local-android-adb", state="device"),
                DeviceDescriptor("emulator-5556", "local-android-adb", state="device"),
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
    fake_cloud_login,
    monkeypatch: pytest.MonkeyPatch,
    core: SimpleNamespace,
    command: str,
) -> None:
    if command == "attach":
        boundary = core.connect
        args = ["device", "app", "open", "https://example.com", "serial"]
        expected = "unexpected failure"
    else:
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
    kwargs = {"url": config.device.serial, "backend": expected_backend}
    if backend == "visual-remote":
        core.connect.assert_awaited_once_with(config.device.device_id, **kwargs)
    else:
        core.connect.assert_awaited_once_with(token=config.device.auth_token, **kwargs)
    assert core.driver.calls == [("press_button", ("home",), {})]
    core.close.assert_awaited_once()
    core.inventory.assert_not_awaited()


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
    if kind == "messages":
        from datetime import datetime

        from mobilerun_core.models.sms import SmsMessage

        entry["detected_sender"] = None
        entry["occurred_at"] = datetime.fromisoformat(entry["occurred_at"]).isoformat()
        message = SmsMessage(
            **{**entry, "occurred_at": datetime.fromisoformat(entry["occurred_at"])}
        )
        run = SimpleNamespace(
            phone_numbers=SimpleNamespace(
                connect=AsyncMock(
                    return_value=SimpleNamespace(
                        messages=AsyncMock(return_value=[message])
                    )
                )
            )
        )
        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def session():
            yield run

        monkeypatch.setattr(module, "AsyncMobilerun", session)
    if kind == "countries":
        monkeypatch.setattr(module, "_countries", AsyncMock(return_value=[model]))
    args = ["number", kind] + (["number-1"] if kind == "messages" else [])
    human = CliRunner().invoke(cli, args)
    assert human.exit_code == 0, human.output
    assert ("Countries · 1" if kind == "countries" else "Messages · 1") in human.output
    assert "{" not in human.output
    machine = CliRunner().invoke(cli, [*args, "--json"])
    assert json.loads(machine.stdout) == [entry]
