"""Offline setup selection and guidance."""

import importlib
import shutil
from unittest.mock import AsyncMock, Mock

import pytest
from click.testing import CliRunner
from mobilerun_core import DeviceDescriptor

from mobilerun.cli.app import cli
from mobilerun.cli.devices.base import selection
from mobilerun.clients.cloud.transport import client as cloud_transport
from mobilerun.config.user_config import MobileConfig


@pytest.fixture
def setup_run(monkeypatch: pytest.MonkeyPatch) -> Mock:
    which = shutil.which
    monkeypatch.setattr(
        shutil, "which", lambda cmd: "/fake/adb" if cmd == "adb" else which(cmd)
    )
    run = Mock()
    run.__aenter__ = AsyncMock(return_value=run)
    run.__aexit__ = AsyncMock(return_value=False)
    run.local.setup_portal = AsyncMock(return_value=Mock(success=True))
    run.local.list_android_devices = AsyncMock(return_value=[])
    monkeypatch.setattr(selection, "AsyncMobilerun", lambda **kw: run)
    monkeypatch.setattr(cloud_transport, "CoreMobilerun", lambda **kw: run)
    monkeypatch.setattr(
        cloud_transport.LoginStore, "resolve_api_key", lambda self: None
    )
    module = importlib.import_module("mobilerun.cli.devices.setup")
    monkeypatch.setattr(module.ConfigLoader, "load", lambda _: MobileConfig())
    return run


def test_setup_help_explains_purpose() -> None:
    result = CliRunner().invoke(cli, ["device", "setup", "--help"])
    assert "local Android" in result.output and "cloud phones" in result.output


def test_setup_without_serial_explains_adb(setup_run: Mock) -> None:
    result = CliRunner().invoke(cli, ["device", "setup"])
    assert "No Android device found over ADB" in result.stderr
    assert "Cloud phones don't need setup" in result.stderr
    setup_run.local.setup_portal.assert_not_awaited()


def test_setup_reports_missing_adb(
    setup_run: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("shutil.which", lambda _: None)
    result = CliRunner().invoke(cli, ["device", "setup"])
    assert "`adb` not found on PATH" in result.output
    assert "No Android device found over ADB" not in result.output


def test_setup_explicit_serial_reports_missing_adb(setup_run, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda _: None)
    result = CliRunner().invoke(cli, ["device", "setup", "emulator-5554"])
    assert "`adb` not found on PATH" in result.output
    setup_run.local.setup_portal.assert_not_awaited()


def test_setup_noninteractive_reports_detected_devices(setup_run, monkeypatch):
    module = importlib.import_module("mobilerun.cli.devices.setup")
    monkeypatch.setattr(module, "is_interactive", lambda: False)
    monkeypatch.setattr(module, "adb_missing", lambda: False)
    monkeypatch.setattr(
        module,
        "discover_devices",
        AsyncMock(
            return_value=[
                DeviceDescriptor(
                    device_id="emulator-5554",
                    backend="local-android-adb",
                    state="device",
                )
            ]
        ),
    )
    result = CliRunner().invoke(cli, ["device", "setup"])
    assert (
        "Found 1 Android device(s); pass DEVICE (e.g. mobilerun device setup emulator-5554)."
        in result.output
    )
    setup_run.local.setup_portal.assert_not_awaited()


def test_setup_reports_unauthorized_phone(
    setup_run: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module("mobilerun.cli.devices.setup")
    monkeypatch.setattr(module, "is_interactive", lambda: True)
    monkeypatch.setattr(
        module,
        "discover_devices",
        AsyncMock(
            return_value=[
                DeviceDescriptor(
                    "usb", "local-android-adb", "android", state="unauthorized"
                )
            ]
        ),
    )
    result = CliRunner().invoke(cli, ["device", "setup"])
    assert "Phone found but not authorized" in result.output


def test_setup_cloud_target_explains_no_setup(setup_run: Mock) -> None:
    result = CliRunner().invoke(
        cli, ["device", "setup", "11111111-1111-1111-1111-111111111111"]
    )
    assert "Cloud phones/iOS devices don't need" in result.stderr
    setup_run.local.setup_portal.assert_not_awaited()


@pytest.mark.parametrize("found", [True, False])
def test_setup_interactive_local_adb_selection(
    setup_run: Mock, monkeypatch: pytest.MonkeyPatch, found: bool
) -> None:
    module = importlib.import_module("mobilerun.cli.devices.setup")
    monkeypatch.setattr(module, "is_interactive", lambda: True)
    devices = (
        [DeviceDescriptor(device_id="usb", backend="local-android-adb", state="device")]
        if found
        else []
    )
    monkeypatch.setattr(module, "discover_devices", AsyncMock(return_value=devices))
    result = CliRunner().invoke(cli, ["device", "setup", "--yes"])
    if found:
        assert result.exit_code == 0, result.output
        assert setup_run.local.setup_portal.await_args.args == ("usb",)
    else:
        assert "No Android device found over ADB" in result.stderr
        setup_run.local.setup_portal.assert_not_awaited()


def test_setup_selects_between_local_adb_devices(
    setup_run: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module("mobilerun.cli.devices.setup")
    monkeypatch.setattr(module, "is_interactive", lambda: True)
    monkeypatch.setattr(
        module,
        "discover_devices",
        AsyncMock(
            return_value=[
                DeviceDescriptor(
                    device_id="usb1", backend="local-android-adb", state="device"
                ),
                DeviceDescriptor(
                    device_id="usb2", backend="local-android-adb", state="device"
                ),
            ]
        ),
    )
    picker = AsyncMock(return_value="usb2")
    monkeypatch.setattr(module, "select_prompt_async", picker)
    result = CliRunner().invoke(cli, ["device", "setup", "--yes"])
    assert result.exit_code == 0, result.output
    picker.assert_awaited_once()
    assert setup_run.local.setup_portal.await_args.args == ("usb2",)
