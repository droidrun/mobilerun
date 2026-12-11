"""Offline coverage for cloud phone creation."""

import json
from unittest.mock import AsyncMock, Mock

import click
import pytest
from click.testing import CliRunner
from mobilerun_core import ConnectProxyRef, DeviceDescriptor

from mobilerun.cli.app import cli
from mobilerun.cli.base.prompts import SelectChoice
from mobilerun.cli.devices.base import selection
from mobilerun.cli.devices.utils import approval
from mobilerun.clients.cloud.transport import client as cloud_transport


@pytest.fixture
def fake_run(monkeypatch: pytest.MonkeyPatch) -> Mock:
    run = Mock()
    run.__aenter__ = AsyncMock(return_value=run)
    run.__aexit__ = AsyncMock(return_value=None)
    run.create_write = AsyncMock()
    phone = Mock()
    phone.info.return_value = DeviceDescriptor(
        device_id="phone-1", backend="cloud", name="Test", state="running"
    )

    async def create_cloud(**kwargs: object) -> Mock:
        await run.gate("device.create_cloud", {})
        await run.create_write(**kwargs)
        return phone

    run.create_cloud = AsyncMock(side_effect=create_cloud)

    def factory(**kwargs: object) -> Mock:
        run.gate = kwargs["hitl_gate"]
        return run

    monkeypatch.setattr(selection, "AsyncMobilerun", factory)

    monkeypatch.setattr(cloud_transport, "CoreMobilerun", factory)
    monkeypatch.setattr(
        cloud_transport.LoginStore, "resolve_api_key", lambda self: "key"
    )
    return run


def test_create_is_listed_in_cloud_help() -> None:
    result = CliRunner().invoke(cli, ["device", "cloud", "--help"])
    assert result.exit_code == 0
    assert "create" in result.output


def test_cloud_menu_explains_reboot_does_not_start_stopped_phone() -> None:
    from mobilerun.cli.devices.cloud import cloud

    ctx = click.Context(cloud)
    hints = {item.value: item.hint for item in cloud.menu_choices(ctx)}
    assert "resume" in hints["reboot"]
    assert "stopped" in hints["reboot"]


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
    assert kwargs["plan"] == "minute"
    assert kwargs["proxy"] == ConnectProxyRef(id="proxy-1")
    assert kwargs["keep"] is True


def test_create_requires_approval(fake_run: Mock) -> None:
    result = CliRunner().invoke(
        cli, ["device", "cloud", "create", "--proxy", "proxy-1"]
    )
    assert result.exit_code == 1 and "--yes" in result.stderr
    fake_run.create_write.assert_not_awaited()


def test_create_json_keeps_approval_output_off_stdout(
    fake_run: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(approval, "is_interactive", lambda: True)

    async def confirm(*args: object, **kwargs: object) -> bool:
        print("Approval prompt")
        return True

    monkeypatch.setattr(approval, "confirm_prompt_async", confirm)
    result = CliRunner().invoke(
        cli, ["device", "cloud", "create", "--proxy", "proxy-1", "--json"]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["id"] == "phone-1"
    assert "Approval prompt" in result.stderr


def test_declined_create_does_not_create(
    fake_run: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(approval, "is_interactive", lambda: True)
    prompt = AsyncMock(return_value=False)
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)
    result = CliRunner().invoke(
        cli, ["device", "cloud", "create", "--proxy", "proxy-1"]
    )
    assert result.exit_code == 1
    prompt.assert_awaited_once_with(
        "Approve device create cloud?\nPhone time uses included credits first, then prepaid credits and permitted paid overage.",
        default=True,
    )
    fake_run.create_write.assert_not_awaited()


def test_missing_proxy_noninteractive(fake_run: Mock) -> None:
    result = CliRunner().invoke(cli, ["device", "cloud", "create", "--yes"])
    assert result.exit_code != 0 and "--proxy" in result.stderr
    fake_run.create_write.assert_not_awaited()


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
        assert fake_run.create_write.await_args.kwargs["proxy"] == ConnectProxyRef(
            id="proxy-1"
        )
    else:
        assert (
            result.exit_code != 0
            and "No Connect proxy found. Create one first: mobilerun proxy create --country de"
            in result.stderr
        )
        picker.assert_not_awaited()
