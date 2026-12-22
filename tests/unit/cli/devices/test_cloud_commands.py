"""Cloud CLI contract at the core factory seam; no SDK or phone connection."""

import json
from typing import Any
from unittest.mock import AsyncMock, Mock

import click
import pytest
from click.testing import CliRunner, Result
from mobilerun_core import CloudLifecycleError, DeviceDescriptor

from mobilerun.cli.app import cli
from mobilerun.cli.base import choices, safety
from mobilerun.cli.devices.base import device, selection
from mobilerun.cli.utils import approval
from mobilerun.cli.utils.prompts import pickers
from mobilerun.clients.cloud.transport import client as cloud_transport
from mobilerun.config.user_config import MobileConfig

CLOUD = "11111111-1111-1111-1111-111111111111"


def invoke(*args: str) -> Result:
    return CliRunner().invoke(cli, ["device", "cloud", *args])


def record(**overrides: Any) -> DeviceDescriptor:
    return DeviceDescriptor(
        **{
            "id": CLOUD,
            "backend": "cloud",
            "name": "Phone",
            "state": "stopped",
            "platform": "android",
            "type": "android_cloud_phone",
            "country": "US",
            "stop_reason": "user_requested",
            **overrides,
        }
    )


class FakeRun:
    def __init__(self) -> None:
        self.metadata: Any = None
        self.device_id = CLOUD
        self.connect = AsyncMock(side_effect=AssertionError("unexpected phone attach"))
        self.client = Mock()
        self.client.devices.retrieve = AsyncMock(
            return_value=Mock(billing_strategy="minute")
        )
        self.refresh = AsyncMock(side_effect=lambda: self.metadata)
        self.dispatch = AsyncMock()
        self.devices = Mock()
        self.devices.get_cloud = Mock(return_value=self)
        self.devices.list = AsyncMock(return_value=[])
        self.devices.list_cloud = AsyncMock(return_value=[])
        self.devices.connect = self.connect
        self.open = Mock(side_effect=self.configure)
        self.closed = Mock()

    def configure(self, **kwargs: Any) -> "FakeRun":
        return self

    async def __aenter__(self) -> "FakeRun":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self.closed()

    async def mutate(self, verb: str, *args: str) -> None:
        await self.dispatch(verb, *args)

    async def stop(self) -> None:
        await self.mutate("stop")

    async def resume(self) -> None:
        await self.mutate("resume")

    async def reboot(self) -> None:
        await self.mutate("reboot")

    async def rename(self, name: str) -> DeviceDescriptor:
        await self.mutate("rename", name)
        return record(name=name)

    async def terminate(self) -> None:
        await self.mutate("terminate")


@pytest.fixture
def run(fake_cloud_login, monkeypatch: pytest.MonkeyPatch) -> FakeRun:
    fake = FakeRun()
    monkeypatch.setattr(selection, "AsyncMobilerun", fake.open)
    monkeypatch.setattr(cloud_transport, "CoreMobilerun", fake.open)
    monkeypatch.setattr(device.ConfigLoader, "load", lambda _: MobileConfig())
    return fake


def interactive(monkeypatch: pytest.MonkeyPatch, *, accepted: bool) -> AsyncMock:
    prompt = AsyncMock(return_value=accepted)
    monkeypatch.setattr(approval, "is_interactive", lambda: True)
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)
    monkeypatch.setattr(safety, "can_prompt", lambda _: True)
    monkeypatch.setattr(safety, "confirm_prompt_async", prompt)
    return prompt


def test_status_json_only_prints_status_fields(run: FakeRun) -> None:
    run.metadata = record()
    result = invoke("status", CLOUD, "--json")
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "id": CLOUD,
        "name": "Phone",
        "state": "stopped",
        "platform": "android",
        "type": "android_cloud_phone",
        "billing_strategy": "minute",
        "stop_reason": "user_requested",
    }
    run.refresh.assert_awaited_once_with()
    run.dispatch.assert_not_awaited()


@pytest.mark.parametrize(
    "verb,message",
    [
        ("status", "stopped"),
        ("stop", "Stopped"),
        ("reboot", "Rebooted"),
        ("terminate", "Terminated"),
    ],
)
def test_cloud_lifecycle_without_phone_connect(
    run: FakeRun, verb: str, message: str
) -> None:
    run.metadata = record()
    flags = ("--yes",) if verb != "status" else ()
    result = invoke(verb, "-d", CLOUD, "--base-url", "https://example.invalid", *flags)
    assert result.exit_code == 0, result.output
    if verb == "status":
        run.refresh.assert_awaited_once_with()
        assert "Phone" in result.stdout and message in result.stdout
    else:
        run.dispatch.assert_awaited_once_with(verb)
        assert f"{message} {CLOUD}" in result.stdout
    assert run.open.call_args.kwargs["base_url"] == "https://example.invalid"
    assert run.open.call_args.kwargs["bearer"] is None
    run.devices.get_cloud.assert_called_once_with(CLOUD)
    run.closed.assert_called_once_with()
    run.connect.assert_not_awaited()


@pytest.mark.parametrize("verb", ["stop", "reboot", "terminate", "resume"])
def test_mutation_without_yes_refuses_noninteractively(run: FakeRun, verb: str) -> None:
    run.metadata = record()
    result = invoke(verb, CLOUD)
    assert result.exit_code == 1 and "--yes" in result.stderr, result.output
    run.dispatch.assert_not_awaited()
    if verb in {"reboot", "resume"}:
        run.open.assert_not_called()
    else:
        run.closed.assert_called_once_with()


def test_stop_remains_nonbillable_and_uses_cli_approval(
    run: FakeRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt = interactive(monkeypatch, accepted=True)
    result = invoke("stop", CLOUD)
    assert result.exit_code == 0 and f"Stopped {CLOUD}" in result.stdout
    prompt.assert_awaited_once_with("Approve device stop?", default=False)
    run.dispatch.assert_awaited_once_with("stop")


@pytest.mark.parametrize("verb", ["reboot", "terminate"])
@pytest.mark.parametrize("accepted", [True, False])
def test_mutation_uses_one_cli_confirmation(
    run: FakeRun,
    monkeypatch: pytest.MonkeyPatch,
    verb: str,
    accepted: bool,
) -> None:
    prompt = interactive(monkeypatch, accepted=accepted)
    result = invoke(verb, CLOUD)
    assert result.exit_code == (0 if accepted else 1), result.output
    message = (
        "May be charged: phone minutes. Continue?"
        if verb == "reboot"
        else f"Approve device terminate (permanently deletes {CLOUD} and its data)?"
    )
    prompt.assert_awaited_once_with(message, default=False)
    if accepted:
        run.dispatch.assert_awaited_once_with(verb)
    else:
        run.dispatch.assert_not_awaited()


def test_resume_does_not_retry_after_dispatch(run: FakeRun) -> None:
    run.metadata = record()
    run.dispatch.side_effect = RuntimeError("request failed")
    result = invoke("resume", CLOUD, "--yes")
    assert result.exit_code == 1, result.output
    run.dispatch.assert_awaited_once_with("resume")


@pytest.mark.parametrize("device_args", [(CLOUD,), ("-d", CLOUD)])
def test_rename_arguments_and_json(run: FakeRun, device_args: tuple[str, ...]) -> None:
    result = invoke(
        "rename",
        *device_args,
        "  New name  ",
        "--json",
        "--yes",
        "--base-url",
        "https://example.invalid",
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"id": CLOUD, "name": "New name"}
    run.dispatch.assert_awaited_once_with("rename", "New name")
    assert run.open.call_args.kwargs["base_url"] == "https://example.invalid"


def test_rename_prompts_after_selecting_device(
    run: FakeRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def name_prompt(label: str) -> str:
        assert label == "Name"
        run.devices.get_cloud.assert_called_once_with(CLOUD)
        return " Phone "

    monkeypatch.setattr(pickers, "is_interactive", lambda: True)
    monkeypatch.setattr(pickers, "text_prompt_async", name_prompt)
    prompt = interactive(monkeypatch, accepted=True)
    result = invoke("rename", CLOUD)
    assert result.exit_code == 0 and f"✓ Renamed {CLOUD} to Phone" in result.stdout
    prompt.assert_awaited_once_with("Approve device rename?", default=False)
    run.dispatch.assert_awaited_once_with("rename", "Phone")


def test_rename_empty_prompt_cancels(
    run: FakeRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pickers, "is_interactive", lambda: True)
    monkeypatch.setattr(pickers, "text_prompt_async", AsyncMock(return_value="  "))
    result = invoke("rename", CLOUD)
    assert result.exit_code == 0, result.output
    run.dispatch.assert_not_awaited()
    run.closed.assert_called_once_with()


@pytest.mark.parametrize("name", [(), ("  ",)])
def test_rename_invalid_noninteractive_name(
    run: FakeRun, name: tuple[str, ...]
) -> None:
    result = invoke("rename", CLOUD, *name)
    assert result.exit_code == 2 and "NAME" in result.stderr
    run.dispatch.assert_not_awaited()
    run.closed.assert_called_once_with()


@pytest.mark.parametrize("json_option", [(), ("--json",)])
def test_rename_safe_core_error_is_reported_on_stderr(
    run: FakeRun, json_option: tuple[str, ...]
) -> None:
    error = CloudLifecycleError("rename", "request rejected", status_code=403)
    error.__cause__ = RuntimeError("secret transport details")
    run.dispatch.side_effect = error
    result = invoke("rename", CLOUD, "New", "--yes", *json_option)
    assert result.exit_code == 1 and str(error) in result.stderr
    assert result.stdout == "" and "secret transport details" not in result.stderr
    run.closed.assert_called_once_with()


@pytest.mark.parametrize("verb", ["rename", "status"])
def test_omitted_cloud_id_picker_uses_only_cloud_choices(
    run: FakeRun, monkeypatch: pytest.MonkeyPatch, verb: str
) -> None:
    run.metadata = record()
    run.devices.list_cloud.return_value = [record()]
    monkeypatch.setattr(device, "is_interactive", lambda: True)
    monkeypatch.setattr(pickers, "is_interactive", lambda: True)
    monkeypatch.setattr(pickers, "text_prompt_async", AsyncMock(return_value="New"))
    result = invoke(verb, "--yes")
    assert result.exit_code == 0 and CLOUD in result.stdout, result.output
    run.devices.list_cloud.assert_awaited_once_with()
    run.devices.list.assert_not_awaited()
    run.open.assert_called_once()
    run.connect.assert_not_awaited()


def test_cloud_choices_order_labels_country_and_read_only(run: FakeRun) -> None:
    run.devices.list_cloud.return_value = [
        record(id="sleep", name=None, country=None),
        record(id="fast", name="Ready", state="running"),
    ]
    ctx = click.Context(click.Command("test"))
    ctx.params["base_url"] = "https://example.invalid"
    result = choices.cloud_devices(ctx)
    assert [(item.value, item.label, item.hint) for item in result] == [
        ("fast", "Ready", "running · US"),
        ("sleep", "sleep", "stopped"),
    ]
    run.devices.list_cloud.assert_awaited_once_with()
    run.devices.get_cloud.assert_not_called()
    assert run.open.call_args.kwargs["base_url"] == "https://example.invalid"
    run.closed.assert_called_once_with()
