"""Consent and one-attempt guarantees for chargeable CLI actions."""

import asyncio
import json
import sys
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import click
import httpx
import pytest
from click.testing import CliRunner
from mobilerun_sdk import APIStatusError

import mobilerun.cli.phone_number as number_cli
from mobilerun.cli.app import cli as app
from mobilerun.cli.base import safety
from mobilerun.clients.cloud.resources import numbers
from mobilerun.clients.cloud.transport import client as cloud_connection
from mobilerun.models.recording import RECORDING_SCHEMA_VERSION


class TTYRunner(CliRunner):
    def __init__(self, stdin, stdout, stderr):
        super().__init__()
        self.ttys = (stdin, stdout, stderr)

    @contextmanager
    def isolation(self, *args, **kwargs):
        with super().isolation(*args, **kwargs) as streams:
            for stream, tty in zip(
                (sys.stdin, sys.stdout, sys.stderr), self.ttys, strict=True
            ):
                stream.isatty = lambda tty=tty: tty
            yield streams


@pytest.mark.parametrize("group", ["number", "mailbox"])
def test_create_shows_api_422_reason(monkeypatch, group):
    response = httpx.Response(
        422, request=httpx.Request("POST", "https://example.test")
    )
    create = AsyncMock(
        side_effect=APIStatusError(
            "invalid", response=response, body={"detail": "Country not available"}
        )
    )

    @asynccontextmanager
    async def client(*args, **kwargs):
        yield NS(numbers=NS(create=create), mailboxes=NS(create=create))

    monkeypatch.setattr(cloud_connection, "cloud_client", client)
    args = ["--country", "US"] if group == "number" else []
    result = CliRunner().invoke(app, [group, "create", "--yes", *args])
    assert result.exit_code == 1
    assert "Country not available" in result.output
    create.assert_awaited_once()


@pytest.mark.parametrize("group", ["number", "mailbox"])
def test_create_plan_choices_match_api_and_reject_auto(group):
    runner = CliRunner()
    help_result = runner.invoke(app, [group, "create", "--help"])
    assert help_result.exit_code == 0
    assert "included_only" in help_result.output
    assert "included quota first, then rent" in help_result.output
    result = runner.invoke(app, [group, "create", "--plan", "auto"])
    assert result.exit_code != 0
    assert "Invalid value for '--plan'" in result.output


@pytest.mark.parametrize(
    "command,plan,interactive,yes,answer,runs,exit_code",
    [
        (command, plan, interactive, yes, answer, runs, exit_code)
        for command, plan in (
            ("number create", None),  # server default can rent
            ("number create", "included"),
            ("number create", "included_only"),
            ("number create", "rent"),
            ("mailbox create", None),
            ("mailbox create", "included"),
            ("mailbox create", "included_only"),
            ("mailbox create", "rent"),
            ("proxy create", None),
            ("number send", None),
        )
        for interactive, yes, answer, runs, exit_code in (
            (True, False, True, 1, 0),
            (True, False, False, 0, 1),
            (True, True, None, 1, 0),
            (False, True, None, 1, 0),
            (False, False, None, 0, 1),
        )
    ],
)
def test_resource_cli_requires_charge_consent(
    monkeypatch,
    command,
    plan,
    interactive,
    yes,
    answer,
    runs,
    exit_code,
):
    data = NS(
        number_id="num",
        state="active",
        checkout_url=None,
        id="mail",
        status="active",
        address="mail@example.test",
        phone_number="+15550100",
        device_binding=None,
    )
    mutate = AsyncMock(return_value=NS(data=data))
    details = AsyncMock(return_value=NS(data=data))
    prompts = []
    client_entries = []

    @asynccontextmanager
    async def client(*args, **kwargs):
        assert "billing" not in kwargs
        client_entries.append(True)
        yield NS(
            numbers=NS(create=mutate, retrieve=details, messages=NS(send=mutate)),
            mailboxes=NS(create=mutate, retrieve=details),
            connect=NS(proxies=NS(buy=mutate)),
        )

    async def confirm(message, *, default):
        mutate.assert_not_awaited()
        assert not client_entries
        assert answer is not None, "unexpected charge prompt"
        assert "?\n" in message and default is True
        if command in {"number create", "mailbox create"}:
            noun = "phone number" if command == "number create" else "mailbox"
            if plan == "included_only":
                expected = f"Create a {noun}?\nIt uses only your plan's included allowance; creation fails if none is left."
            elif plan == "rent":
                expected = f"Rent a {noun}?\nThis skips the included allowance; a payment link opens to complete the purchase."
            else:
                expected = f"Create a {noun}?\nIt uses your plan's included allowance. If it exceeds the allowance, a payment link opens to complete the purchase."
            assert message == expected
        prompts.append(message)
        return answer

    monkeypatch.setattr(safety, "confirm_prompt_async", confirm)
    monkeypatch.setattr(cloud_connection, "cloud_client", client)
    args = command.split()
    if command == "number create":
        args += ["--country", "US"]
    elif command == "proxy create":
        mutate.return_value = NS(
            id="proxy",
            status="active",
            payment_url=None,
            name="Proxy",
            country="US",
            type="residential",
            billing_mode="paid",
        )
        args += ["--country", "US", "--type", "residential"]
    elif command == "number send":
        mutate.return_value = NS(
            data=NS(
                id="m1",
                direction="outbound",
                status="queued",
                occurred_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
                body=None,
                peer_number=None,
                detected_sender=None,
            )
        )
        args += ["number-id", "+15550100", "hello"]
    if plan is not None:
        args += ["--plan", plan]

    result = TTYRunner(interactive, interactive, interactive).invoke(
        app, [*args, *(["--yes"] if yes else [])]
    )
    assert result.exit_code == exit_code, result.output
    assert len(prompts) == (answer is not None)
    assert mutate.await_count == runs
    assert len(client_entries) == runs + details.await_count
    if runs and command in {"number create", "mailbox create"}:
        if plan is None:
            assert "billing_preference" not in mutate.await_args.kwargs
        else:
            assert mutate.await_args.kwargs["billing_preference"] == plan
    if answer is False:
        assert "Cancelled" in result.stderr
    elif exit_code:
        assert "without confirmation; pass --yes" in result.stderr


@pytest.mark.parametrize("command", ["number create", "mailbox create"])
def test_included_only_never_retries_with_rent(monkeypatch, command):
    from mobilerun.errors.cloud import IncludedCapacityUnavailable

    mutate = AsyncMock(
        side_effect=IncludedCapacityUnavailable(resource=command.split()[0])
    )
    prompt = AsyncMock(return_value=True)

    @asynccontextmanager
    async def client(*args, **kwargs):
        yield NS(numbers=NS(create=mutate), mailboxes=NS(create=mutate))

    monkeypatch.setattr(cloud_connection, "cloud_client", client)
    monkeypatch.setattr(safety, "confirm_prompt_async", prompt)
    args = ["--country", "US"] if command.startswith("number") else []
    result = CliRunner().invoke(
        app, [*command.split(), *args, "--plan", "included_only", "--yes"]
    )
    assert result.exit_code == 1, result.output
    assert mutate.await_count == 1
    assert mutate.await_args.kwargs["billing_preference"] == "included_only"
    prompt.assert_not_awaited()


@pytest.mark.parametrize("allowed", [True, False])
def test_typed_sms_records_one_explicit_outcome(tmp_path, allowed):
    from contextlib import nullcontext

    from mobilerun.core.phone_number import CloudPhoneNumber
    from mobilerun.core.runs import ActionRecording
    from mobilerun.errors import CloudPermissionDenied
    from tests.support.devices import fake_device
    from tests.support.macro import read_run_steps

    send = AsyncMock(
        return_value=NS(
            data=NS(
                id="m1",
                direction="outbound",
                status="queued",
                occurred_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
                body="hello",
                peer_number=None,
                detected_sender=None,
            )
        )
    )
    release = AsyncMock()
    retrieve = AsyncMock(
        return_value=NS(
            data=NS(phone_number="+15550100", state="active", device_binding=None)
        )
    )
    sdk = NS(numbers=NS(messages=NS(send=send), cancel=release, retrieve=retrieve))
    if not allowed:
        send.side_effect = CloudPermissionDenied(status=403)

    async def run():
        phone = fake_device()
        async with ActionRecording(phone, runs_dir=tmp_path) as rec:
            async with CloudPhoneNumber("number-id", client=sdk) as number:
                with nullcontext() if allowed else pytest.raises(CloudPermissionDenied):
                    async with rec.record_extension(
                        "sms.send", {"to": "5550100", "text": "hello"}
                    ):
                        await number.send("5550100", "hello")
        return rec.run_dir

    (row,) = read_run_steps(asyncio.run(run()))
    assert row.schema_version == RECORDING_SCHEMA_VERSION and row.ok is allowed
    assert row.action.name == "extension_call"
    assert row.action.scope == "extension"
    assert row.action.arguments == {
        "name": "sms.send",
        "arguments": {"to": "5550100", "text": "hello"},
    }
    send.assert_awaited_once_with("number-id", to="5550100", body="hello")
    release.assert_not_awaited()


def test_number_create_json_refuses_without_country_lookup(monkeypatch):
    countries = AsyncMock(side_effect=AssertionError("unexpected country lookup"))
    monkeypatch.setattr(numbers.Numbers, "countries", countries)

    result = TTYRunner(True, True, False).invoke(app, ["number", "create", "--json"])

    assert result.exit_code == 1
    assert "without confirmation; pass --yes" in result.stderr
    assert result.stdout == ""
    countries.assert_not_called()


@pytest.mark.parametrize("stdout_tty", [True, False])
def test_number_create_json_picker_runs_before_confirmation_on_stderr(
    monkeypatch, stdout_tty
):
    events = []

    async def confirm(message, *, default):
        events.append("confirm")
        return True

    async def countries():
        events.append("countries")
        return NS(
            data=NS(items=[NS(country="us", name="United States", in_stock=True)])
        )

    async def pick(message, choices):
        events.append("pick")
        click.echo(message)
        return choices[0].value

    async def create(**kwargs):
        events.append("create")
        assert kwargs["country"] == "US" and kwargs["billing_preference"] == "rent"
        return NS(data=NS(number_id="num", state="active", checkout_url=None))

    monkeypatch.setattr(safety, "confirm_prompt_async", confirm)
    monkeypatch.setattr(number_cli, "_included_counts", AsyncMock(return_value=[2]))
    monkeypatch.setattr(number_cli, "select_prompt", pick)

    @asynccontextmanager
    async def client(*args, **kwargs):
        yield NS(
            numbers=NS(
                create=create,
                countries=countries,
                retrieve=AsyncMock(
                    return_value=NS(
                        data=NS(
                            id="num",
                            state="active",
                            phone_number="+15550100",
                            country_code="US",
                            label=None,
                            device_binding=None,
                            checkout_url=None,
                        )
                    )
                ),
            )
        )

    monkeypatch.setattr(cloud_connection, "cloud_client", client)
    result = TTYRunner(True, stdout_tty, True).invoke(
        app, ["number", "create", "--plan", "rent", "--json"]
    )

    assert result.exit_code == 0, result.output
    assert events == ["countries", "pick", "confirm", "create"]
    assert "Choose a number country" in result.stderr
    assert json.loads(result.stdout) == {
        "id": "num",
        "status": "active",
        "phone_number": "+15550100",
    }
