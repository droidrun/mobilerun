"""Exercise billing consent through one fake Click command."""

import asyncio
import json
import sys
from contextlib import asynccontextmanager, contextmanager
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import click
import pytest
from click.testing import CliRunner

import mobilerun.cli.phone_number as number_cli
from mobilerun.cli.app import cli as app
from mobilerun.cli.base import menu, safety
from mobilerun.cli.base.billing import billing_option, invoke_with_billing
from mobilerun.clients.cloud import client as cloud_connection
from mobilerun.clients.cloud import numbers
from mobilerun.clients.cloud.billing_policy import BillingPolicy
from mobilerun.models.billing import Billing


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


@pytest.mark.parametrize(
    "mode,ttys,yes,answer,exit_code,attempts",
    [
        (Billing.PAID, (True, True, True), False, None, 0, [Billing.PAID]),
        (
            Billing.INCLUDED,
            (True, False, True),
            False,
            True,
            0,
            [Billing.INCLUDED, Billing.PAID],
        ),
        (Billing.INCLUDED, (True, True, True), False, False, 1, [Billing.INCLUDED]),
        (Billing.INCLUDED, (True, True, False), False, None, 1, [Billing.INCLUDED]),
        (Billing.INCLUDED, (False, True, True), False, None, 1, [Billing.INCLUDED]),
        (
            Billing.NO_COMMERCE,
            (False, False, False),
            True,
            None,
            0,
            [Billing.NO_COMMERCE, Billing.PAID],
        ),
    ],
)
def test_cli_billing_retry(monkeypatch, mode, ttys, yes, answer, exit_code, attempts):
    attempted = []
    purchased = []
    prompts = []

    async def purchase(*, billing):
        billing = BillingPolicy(billing).require(Billing.PAID, "Buy Connect proxy")
        purchased.append(billing)
        return "proxy-id"

    def operation(billing):
        attempted.append(billing)
        return purchase(billing=billing)

    async def prompt(message, *, default):
        assert answer is not None, "unexpected billing prompt"
        assert "Buy Connect proxy" in message
        assert default is False
        prompts.append(message)
        click.echo(message)
        return answer

    monkeypatch.setattr(safety, "confirm_prompt_async", prompt)

    @click.group(cls=menu.MenuGroup)
    def cli():
        pass

    @cli.command()
    @click.option("--yes", is_flag=True)
    @billing_option
    def buy(billing, yes):
        result, effective = asyncio.run(
            invoke_with_billing(operation, Billing(billing), yes=yes)
        )
        click.echo(f"{result} {effective}")

    result = TTYRunner(*ttys).invoke(
        cli, ["buy", "--billing", mode.value, *(["--yes"] if yes else [])]
    )
    assert result.exit_code == exit_code, result.output
    assert attempted == attempts
    assert len(prompts) == (answer is not None)
    if attempts[-1] is Billing.PAID:
        assert result.stdout == "proxy-id paid\n"
        assert purchased == [Billing.PAID]
    else:
        assert not result.stdout
        assert not purchased
    if answer is False:
        assert "Cancelled" in result.stderr
    elif exit_code:
        assert all(
            hint in result.stderr
            for hint in ("--yes", "yes=True", "MOBILERUN_BILLING=paid")
        )


@pytest.mark.parametrize(
    "command,plan,mode,interactive,yes,answer,runs,exit_code",
    [
        pytest.param(command, plan, *case)
        for command, plan in (
            ("number create", "rent"),
            ("mailbox create", "rent"),
            ("proxy buy", None),
            ("number send", None),
        )
        for case in (
            ("included", True, False, True, 1, 0),
            ("included", True, False, False, 0, 1),
            ("included", False, True, None, 1, 0),
            ("included", False, False, None, 0, 1),
            ("no_commerce", False, True, None, 1, 0),
        )
    ]
    + [
        (command, "included", "paid", interactive, False, None, 1, 0)
        for command in ("number create", "mailbox create")
        for interactive in (True, False)
    ]
    + [
        (command, plan, "paid", interactive, yes, answer, runs, exit_code)
        for command, plan in (
            ("number create", None),  # default auto can rent
            ("number create", "rent"),
            ("mailbox create", None),
            ("mailbox create", "rent"),
            ("proxy buy", None),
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
def test_resource_cli_retries_only_guarded_operation(
    monkeypatch, command, plan, mode, interactive, yes, answer, runs, exit_code
):
    data = NS(
        number_id="num",
        state="active",
        checkout_url=None,
        id="mail",
        status="active",
        address="mail@example.test",
        phone_number="+15550100",
    )
    mutate = AsyncMock(return_value=NS(data=data))
    details = AsyncMock(return_value=NS(data=data))
    prompts = []
    client_entries = []

    @asynccontextmanager
    async def client(*args, **kwargs):
        client_entries.append(kwargs["billing"])
        yield NS(
            numbers=NS(create=mutate, retrieve=details, messages=NS(send=mutate)),
            mailboxes=NS(create=mutate, retrieve=details),
            connect=NS(proxies=NS(buy=mutate)),
        )

    async def confirm(message, *, default):
        mutate.assert_not_awaited()
        assert not client_entries
        assert answer is not None, "unexpected billing prompt"
        assert "charges may apply" in message and default is False
        prompts.append(message)
        return answer

    monkeypatch.setattr(safety, "confirm_prompt_async", confirm)
    monkeypatch.setenv("MOBILERUN_BILLING", mode)
    monkeypatch.setattr(cloud_connection, "cloud_client", client)
    args = command.split()
    if command == "number create":
        args += ["--country", "US"]
    elif command == "proxy buy":
        mutate.return_value = NS(
            id="proxy",
            status="active",
            payment_url=None,
            name="Proxy",
            country="US",
            type="residential",
            billing_mode="paid",
        )
        args += ["--country", "US"]
    elif command == "number send":
        args += ["number-id", "+15550100", "hello"]
    if plan is not None:
        args += ["--plan", plan]

    result = TTYRunner(interactive, interactive, interactive).invoke(
        app, [*args, *(["--yes"] if yes else [])]
    )
    assert result.exit_code == exit_code, result.output
    assert len(prompts) == (answer is not None)
    assert mutate.await_count == runs
    assert client_entries == [Billing.PAID] * (runs + details.await_count)
    if plan == "included":
        assert mutate.await_args.kwargs["billing_preference"] == "included_only"
    if answer is False:
        assert "Cancelled" in result.stderr
    elif exit_code and mode == "paid":
        assert "without confirmation; pass --yes" in result.stderr
    elif exit_code:
        assert all(
            hint in result.stderr
            for hint in ("--yes", "yes=True", "MOBILERUN_BILLING=paid")
        )


@pytest.mark.parametrize("command", ["number create", "mailbox create"])
def test_included_auto_never_retries_with_metered_billing(monkeypatch, command):
    from mobilerun.errors.cloud import IncludedCapacityUnavailable

    mutate = AsyncMock(
        side_effect=IncludedCapacityUnavailable(resource=command.split()[0])
    )
    prompt = AsyncMock(return_value=True)

    @asynccontextmanager
    async def client(*args, billing, **kwargs):
        assert billing is Billing.INCLUDED
        yield NS(numbers=NS(create=mutate), mailboxes=NS(create=mutate))

    monkeypatch.setattr(cloud_connection, "cloud_client", client)
    monkeypatch.setattr(safety, "confirm_prompt_async", prompt)
    args = ["--country", "US"] if command.startswith("number") else []
    result = CliRunner().invoke(
        app, [*command.split(), *args, "--billing", "included", "--yes"]
    )
    assert result.exit_code == 1, result.output
    assert mutate.await_count == 1
    assert mutate.await_args.kwargs["billing_preference"] == "included_only"
    prompt.assert_not_awaited()


@pytest.mark.parametrize("mode", [Billing.PAID, Billing.INCLUDED, Billing.NO_COMMERCE])
def test_typed_sms_records_one_explicit_schema_two_outcome(tmp_path, mode):
    from contextlib import nullcontext

    from mobilerun.core.phone_number import CloudPhoneNumber
    from mobilerun.core.runs import ActionRecording
    from mobilerun.errors.cloud import BillingRequired
    from tests.support.devices import fake_device
    from tests.support.macro import read_run_steps

    send = AsyncMock()
    release = AsyncMock()
    retrieve = AsyncMock(
        return_value=NS(
            data=NS(phone_number="+15550100", state="active", device_binding=None)
        )
    )
    sdk = NS(numbers=NS(messages=NS(send=send), cancel=release, retrieve=retrieve))
    allowed = mode is Billing.PAID

    async def run():
        phone = fake_device()
        async with ActionRecording(phone, runs_dir=tmp_path) as rec:
            async with CloudPhoneNumber(
                "number-id", billing=mode, client=sdk
            ) as number:
                with nullcontext() if allowed else pytest.raises(BillingRequired):
                    async with rec.extension_call(
                        "sms.send", {"to": "***", "text": "***"}
                    ):
                        await number.send("5550100", "hello")
        return rec.run_dir

    (row,) = read_run_steps(asyncio.run(run()))
    assert row.schema_version == 2 and row.ok is allowed
    assert row.action.name == "extension_call"
    assert row.action.scope == "extension"
    assert row.action.arguments == {
        "name": "sms.send",
        "arguments": {"to": "***", "text": "***"},
    }
    if allowed:
        send.assert_awaited_once_with("number-id", to="5550100", body="hello")
    else:
        send.assert_not_awaited()
    release.assert_not_awaited()


@pytest.mark.parametrize(
    "mode,plan,error",
    [
        ("paid", "auto", "without confirmation; pass --yes"),
        ("included", "rent", "--yes"),
        ("no_commerce", "auto", "--yes"),
    ],
)
def test_number_create_json_refuses_without_country_lookup(
    monkeypatch, mode, plan, error
):
    countries = AsyncMock(side_effect=AssertionError("unexpected country lookup"))
    monkeypatch.setattr(numbers.Numbers, "countries", countries)

    result = TTYRunner(True, True, False).invoke(
        app, ["number", "create", "--billing", mode, "--plan", plan, "--json"]
    )

    assert result.exit_code == 1
    assert error in result.stderr
    assert result.stdout == ""
    countries.assert_not_called()


@pytest.mark.parametrize("stdout_tty", [True, False])
def test_number_create_json_picker_runs_before_escalation_on_stderr(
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
        assert kwargs["country"] == "us" and kwargs["billing_preference"] == "rent"
        return NS(data=NS(number_id="num", state="active", checkout_url=None))

    monkeypatch.setattr(safety, "confirm_prompt_async", confirm)
    monkeypatch.setattr(number_cli, "_included_counts", AsyncMock(return_value=[2]))
    monkeypatch.setattr(number_cli, "select_prompt", pick)

    @asynccontextmanager
    async def client(*args, **kwargs):
        if kwargs["billing"] is Billing.INCLUDED:
            yield NS(numbers=NS(countries=countries))
            return
        assert kwargs["billing"] is Billing.PAID
        yield NS(
            numbers=NS(
                create=create,
                retrieve=AsyncMock(
                    return_value=NS(data=NS(state="active", phone_number="+15550100"))
                ),
            )
        )

    monkeypatch.setattr(cloud_connection, "cloud_client", client)
    result = TTYRunner(True, stdout_tty, True).invoke(
        app, ["number", "create", "--plan", "rent", "--billing", "included", "--json"]
    )

    assert result.exit_code == 0, result.output
    assert events == ["countries", "pick", "confirm", "create"]
    assert "Choose a number country" in result.stderr
    assert json.loads(result.stdout) == {
        "id": "num",
        "status": "active",
        "phone_number": "+15550100",
    }
