"""Cloud CLI contract with offline SDK operations and no phone connection."""

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, Mock

import click
import pytest
from click.testing import CliRunner, Result
from mobilerun_core import CloudLifecycleError, DeviceInfo
from mobilerun_core.domains import CloudDevices
from mobilerun_sdk import not_given

from mobilerun.cli.app import cli
from mobilerun.cli.base import choices
from mobilerun.cli.devices.base import device
from mobilerun.cli.devices.utils import approval
from mobilerun.cli.devices.utils.prompts import pickers
from mobilerun.clients.cloud.transport import client as cloud_transport
from mobilerun.config.user_config import MobileConfig

CLOUD = "11111111-1111-1111-1111-111111111111"


def invoke(*args: str) -> Result:
    return CliRunner().invoke(cli, ["device", "cloud", *args])


def record(**overrides: Any) -> DeviceInfo:
    return DeviceInfo(
        **{
            "id": CLOUD,
            "backend": "cloud",
            "name": "Phone",
            "state": "stopped",
            "platform": "android",
            "type": "android_cloud_phone",
            "billing_strategy": "minute",
            "country": "US",
            "stop_reason": "user_requested",
            **overrides,
        }
    )


class FakeRun:
    def __init__(self):
        from unittest.mock import create_autospec

        from mobilerun_sdk import AsyncMobilerun

        self.sdk = AsyncMobilerun(api_key="test")
        self.devices = create_autospec(type(self.sdk.devices), instance=True)
        self.refresh = self.devices.retrieve
        self.refresh.side_effect = lambda id, **kwargs: self.metadata
        self.open = Mock(return_value=self)
        self.closed = Mock()
        self.lookup = AsyncMock(side_effect=CloudDevices.get)
        self.list_cloud_devices = AsyncMock(return_value=[])
        self.list_devices = AsyncMock(return_value=[])
        self.dispatch = AsyncMock()
        self.with_options = Mock(return_value=self)

        def operation(verb):
            async def write(id, **kwargs):
                assert id == CLOUD
                await self.dispatch(verb, *kwargs.values())

            return write

        for verb in ("stop", "reboot", "resume", "terminate", "rename"):
            getattr(
                self.devices, "set_name" if verb == "rename" else verb
            ).side_effect = operation(verb)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.sdk.close()
        self.closed()


@pytest.fixture
def run(monkeypatch):
    from tests.support.devices import inventory_rows

    fake = FakeRun()
    monkeypatch.setattr(cloud_transport, "_GuardedCloudClient", fake.open)
    monkeypatch.setattr(CloudDevices, "get", lambda self, id: fake.lookup(self, id))
    monkeypatch.setattr(
        "mobilerun_core.domains.CloudDevices.list",
        inventory_rows(fake.list_cloud_devices),
    )
    monkeypatch.setattr(
        "mobilerun_core.LocalDevices.list", inventory_rows(fake.list_devices)
    )
    monkeypatch.setattr(
        cloud_transport.LoginStore, "resolve_api_key", lambda self: "test-bearer"
    )
    monkeypatch.setattr(device.ConfigLoader, "load", lambda _: MobileConfig())
    return fake


def interactive(monkeypatch: pytest.MonkeyPatch, *, accepted: bool) -> AsyncMock:
    prompt = AsyncMock(return_value=accepted)
    monkeypatch.setattr(approval, "is_interactive", lambda: True)
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)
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
    run.refresh.assert_awaited_once_with(
        CLOUD, extra_headers=None, extra_query=None, extra_body=None, timeout=not_given
    )
    run.dispatch.assert_not_awaited()


@pytest.mark.parametrize("verb", ["stop", "rename", "resume", "reboot", "terminate"])
def test_mutations_use_one_shared_yes_option(verb: str) -> None:
    result = invoke(verb, "--help")
    assert result.exit_code == 0 and result.stdout.count("--yes") == 1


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
        run.refresh.assert_awaited_once_with(
            CLOUD,
            extra_headers=None,
            extra_query=None,
            extra_body=None,
            timeout=not_given,
        )
        assert "Phone" in result.stdout and message in result.stdout
    else:
        run.dispatch.assert_awaited_once_with(verb)
        assert f"{message} {CLOUD}" in result.stdout
    assert run.open.call_args.kwargs["base_url"] == "https://example.invalid"
    assert run.open.call_args.kwargs["api_key"] == "test-bearer"
    if verb != "status":
        run.with_options.assert_called_once_with(max_retries=0)
    run.closed.assert_called_once_with()
    if verb == "status":
        run.lookup.assert_awaited_once()
    else:
        run.lookup.assert_not_awaited()


@pytest.mark.parametrize("verb", ["stop", "reboot", "terminate", "resume"])
def test_mutation_without_yes_refuses_noninteractively(run: FakeRun, verb: str) -> None:
    run.metadata = record()
    result = invoke(verb, CLOUD)
    assert result.exit_code == 1 and "--yes" in result.stderr, result.output
    run.dispatch.assert_not_awaited()
    run.closed.assert_called_once_with()


def test_stop_remains_nonbillable_and_uses_core_approval(
    run: FakeRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt = interactive(monkeypatch, accepted=True)
    result = invoke("stop", CLOUD)
    assert result.exit_code == 0 and f"Stopped {CLOUD}" in result.stdout
    prompt.assert_awaited_once_with("Approve device stop?", default=False)
    run.dispatch.assert_awaited_once_with("stop")


@pytest.mark.parametrize("verb", ["reboot", "terminate"])
@pytest.mark.parametrize("accepted", [True, False])
def test_destructive_mutation_uses_one_core_confirmation(
    run: FakeRun,
    monkeypatch: pytest.MonkeyPatch,
    verb: str,
    accepted: bool,
) -> None:
    prompt = interactive(monkeypatch, accepted=accepted)
    result = invoke(verb, CLOUD)
    assert result.exit_code == (0 if accepted else 1), result.output
    prompt.assert_awaited_once_with(f"Approve device {verb}?", default=False)
    if accepted:
        run.dispatch.assert_awaited_once_with(verb)
    else:
        run.dispatch.assert_not_awaited()


def test_removed_billing_option_is_rejected(run: FakeRun) -> None:
    run.metadata = record(billing_strategy="subscription")
    result = invoke("resume", CLOUD, "--billing", "included", "--yes")
    assert result.exit_code == 2 and "No such option" in result.stderr
    run.open.assert_not_called()
    run.dispatch.assert_not_awaited()


def test_paid_resume_warns_about_charges(
    run: FakeRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    run.metadata = record(billing_strategy="subscription")
    prompt = interactive(monkeypatch, accepted=True)
    result = invoke("resume", CLOUD)
    assert result.exit_code == 0, result.output
    assert f"Resumed {CLOUD}" in result.stdout
    run.with_options.assert_called_once_with(max_retries=0)
    run.refresh.assert_not_awaited()
    run.dispatch.assert_awaited_once_with("resume")
    prompt.assert_awaited_once_with(
        "Approve device resume?\nPhone time uses included credits first, then prepaid credits and permitted paid overage.",
        default=True,
    )


def test_paid_resume_still_requires_approval_noninteractively(run: FakeRun) -> None:
    run.metadata = record(billing_strategy="subscription")
    result = invoke("resume", CLOUD)
    assert result.exit_code == 1 and "--yes" in result.stderr, result.output
    run.dispatch.assert_not_awaited()


def test_resume_declined_paid_consent_does_not_dispatch(
    run: FakeRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    run.metadata = record()
    prompt = interactive(monkeypatch, accepted=False)
    result = invoke("resume", CLOUD)
    assert result.exit_code == 1 and "not approved" in result.stderr, result.output
    prompt.assert_awaited_once()
    run.dispatch.assert_not_awaited()


def test_resume_yes_supplies_explicit_consent_without_prompt(
    run: FakeRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    run.metadata = record()
    prompt = interactive(monkeypatch, accepted=False)
    result = invoke("resume", CLOUD, "-y")
    assert result.exit_code == 0, result.output
    prompt.assert_not_awaited()
    run.dispatch.assert_awaited_once_with("resume")


@pytest.mark.parametrize("strategy", ["subscription", "minute"])
def test_resume_does_not_retry_after_dispatch(run: FakeRun, strategy: str) -> None:
    run.metadata = record(billing_strategy=strategy)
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
        run.open.assert_called_once()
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
    run.list_cloud_devices.return_value = [record()]
    monkeypatch.setattr(device, "is_interactive", lambda: True)
    monkeypatch.setattr(pickers, "is_interactive", lambda: True)
    monkeypatch.setattr(pickers, "text_prompt_async", AsyncMock(return_value="New"))
    result = invoke(verb, "--yes")
    assert result.exit_code == 0 and CLOUD in result.stdout, result.output
    run.list_cloud_devices.assert_awaited_once_with()
    run.list_devices.assert_not_awaited()
    run.open.assert_called_once()
    if verb == "status":
        run.lookup.assert_awaited_once()
    else:
        run.lookup.assert_not_awaited()


def test_cloud_choices_order_labels_country_and_read_only(run: FakeRun) -> None:
    run.list_cloud_devices.return_value = [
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
    run.list_cloud_devices.assert_awaited_once_with()
    run.lookup.assert_not_awaited()
    assert run.open.call_args.kwargs["base_url"] == "https://example.invalid"
    run.closed.assert_called_once_with()


@pytest.mark.parametrize(
    "action",
    ["device.terminate", "device.delete", "device.release", "device.replace_proxy"],
)
def test_destructive_approval_stays_default_no_even_if_chargeable(monkeypatch, action):
    from mobilerun.cli.devices.utils import approval

    monkeypatch.setattr(approval, "is_interactive", lambda: True)
    prompt = AsyncMock(return_value=True)
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)
    asyncio.run(approval.cli_hitl_gate()(action, {"may_be_charged": True}))
    assert prompt.await_args.kwargs["default"] is False


def test_rejected_sdk_write_is_translated_once_and_client_closes(run: FakeRun):
    import httpx
    from mobilerun_sdk import PermissionDeniedError

    run.dispatch.side_effect = PermissionDeniedError(
        "transport-canary",
        response=httpx.Response(
            403, request=httpx.Request("POST", "https://example.invalid")
        ),
        body=None,
    )
    result = invoke("stop", CLOUD, "--yes")
    run.dispatch.assert_awaited_once_with("stop")
    run.closed.assert_called_once_with()
    assert result.exit_code == 1
    assert "permission" in result.stderr.lower(), result.stderr
    assert "transport-canary" not in result.output
