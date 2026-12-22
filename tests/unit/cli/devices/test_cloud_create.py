"""Offline coverage for cloud phone creation."""

import asyncio
import json
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from click.testing import CliRunner
from mobilerun_core import DeviceDescriptor
from mobilerun_sdk import APIConnectionError

from mobilerun.cli.app import cli
from mobilerun.cli.devices.base import selection
from mobilerun.clients.cloud.transport import client as cloud_transport
from mobilerun.models.cli import SelectChoice


@pytest.fixture
def fake_run(fake_cloud_login, monkeypatch: pytest.MonkeyPatch) -> Mock:
    run = Mock()
    run.__aenter__ = AsyncMock(return_value=run)
    run.__aexit__ = AsyncMock(return_value=None)
    phone = Mock()
    phone.info.return_value = DeviceDescriptor(
        id="phone-1", backend="cloud", name="Test", state="running"
    )

    run.devices.create_cloud = AsyncMock(return_value=phone)
    run.create_write = run.devices.create_cloud

    def factory(**kwargs: object) -> Mock:
        return run

    monkeypatch.setattr(selection, "AsyncMobilerun", factory)

    monkeypatch.setattr(cloud_transport, "CoreMobilerun", factory)
    return run


def test_create_json_maps_options(fake_run: Mock) -> None:
    result = CliRunner().invoke(
        cli,
        [
            "device",
            "cloud",
            "create",
            "--name",
            "Test",
            "--plan",
            "minute",
            "--device-type",
            "android_cloud_phone",
            "--android-version",
            "14",
            "--app",
            "app-1",
            "--ready-timeout",
            "42.5",
            "--proxy",
            "proxy-1",
            "--yes",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "id": "phone-1",
        "name": "Test",
        "state": "running",
    }
    kwargs = fake_run.create_write.await_args.kwargs
    assert kwargs["name"] == "Test"
    assert kwargs["billing"] == "minute"
    assert kwargs["device_type"] == "android_cloud_phone"
    assert kwargs["android_version"] == 14
    assert kwargs["apps"] == ("app-1",)
    assert kwargs["ready_timeout"] == 42.5
    assert kwargs["keep"] is True
    assert kwargs["proxy"] == {"connect": {"id": "proxy-1"}}
    fake_run.__aexit__.assert_awaited_once()


def test_missing_proxy_noninteractive(fake_run: Mock) -> None:
    result = CliRunner().invoke(cli, ["device", "cloud", "create", "--yes"])
    assert result.exit_code != 0 and "--proxy" in result.stderr
    fake_run.create_write.assert_not_awaited()


def test_create_without_type_defaults_to_android_cloud_phone(fake_run: Mock) -> None:
    result = CliRunner().invoke(
        cli, ["device", "cloud", "create", "--proxy", "proxy-1", "--yes", "--json"]
    )

    assert result.exit_code == 0, result.output
    fake_run.create_write.assert_awaited_once_with(
        device_type="android_cloud_phone",
        proxy={"connect": {"id": "proxy-1"}},
        keep=True,
        ready_timeout=300.0,
    )


@pytest.mark.parametrize("receipt", [False, True])
def test_create_transport_failure_reports_what_to_check(fake_run: Mock, receipt: bool):
    error = APIConnectionError(
        request=httpx.Request("GET" if receipt else "POST", "https://example.test")
    )
    if receipt:
        error.add_note("Cloud create returned device phone-1")
        error.add_note(
            "Cloud create rollback failed; check the device state before retrying."
        )
    fake_run.create_write.side_effect = error

    result = CliRunner().invoke(
        cli, ["device", "cloud", "create", "--proxy", "proxy-1", "--yes", "--json"]
    )

    assert result.exit_code == 1
    assert result.stdout == ""
    assert (
        "creation outcome unknown; check inventory before retrying"
        in result.stderr.lower()
    ) is not receipt
    if receipt:
        assert "rollback failed; check the device state" in result.stderr
    fake_run.create_write.assert_awaited_once()


def test_create_non_sdk_failure_reports_rollback_note(fake_run: Mock):
    error = RuntimeError("private implementation detail")
    error.add_note("Cloud create returned device phone-1")
    error.add_note(
        "Cloud create rollback failed; check the device state before retrying."
    )
    fake_run.create_write.side_effect = error

    result = CliRunner().invoke(
        cli, ["device", "cloud", "create", "--proxy", "proxy-1", "--yes", "--json"]
    )

    assert result.exit_code == 1
    assert result.stdout == ""
    assert "Cloud create returned device phone-1" in result.stderr
    assert "rollback failed; check the device state" in result.stderr
    assert "private implementation detail" not in result.stderr


@pytest.mark.parametrize("interrupt", [asyncio.CancelledError, KeyboardInterrupt])
def test_create_interrupt_reports_device_receipt(fake_run: Mock, interrupt):
    error = interrupt()
    error.add_note("Cloud create returned device phone-1")
    error.add_note(
        "Cloud create rollback failed; check the device state before retrying."
    )
    fake_run.create_write.side_effect = error

    result = CliRunner().invoke(
        cli, ["device", "cloud", "create", "--proxy", "proxy-1", "--yes", "--json"]
    )

    assert result.exit_code == 130
    assert result.stdout == ""
    assert "Cloud create returned device phone-1" in result.stderr
    assert result.stderr.count("phone-1") == 1
    assert "rollback failed; check the device state" in result.stderr


@pytest.mark.parametrize("found", [True, False])
def test_interactive_proxy_picker(
    fake_run: Mock, monkeypatch: pytest.MonkeyPatch, found: bool
) -> None:
    import importlib

    module = importlib.import_module("mobilerun.cli.devices.cloud.create")
    monkeypatch.setattr(module, "is_interactive", lambda: True)
    monkeypatch.setattr(
        module.choices,
        "proxies",
        lambda ctx, *, usable_only: (
            [SelectChoice("proxy-1", "proxy-1")] if found and usable_only else []
        ),
    )
    picker = AsyncMock(return_value="proxy-1")
    monkeypatch.setattr(module, "select_prompt_async", picker)
    result = CliRunner().invoke(cli, ["device", "cloud", "create", "--yes"])
    if found:
        assert result.exit_code == 0, result.output
        picker.assert_awaited_once()
        assert fake_run.create_write.await_args.kwargs["proxy"] == {
            "connect": {"id": "proxy-1"}
        }
    else:
        assert (
            result.exit_code != 0
            and "No Connect proxy found. Create one first: mobilerun proxy create --country de"
            in result.stderr
        )
        picker.assert_not_awaited()
