"""Consent and one-attempt guarantees for chargeable CLI actions."""

import asyncio
import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import click
import httpx
import pytest
from click.testing import CliRunner
from mobilerun_core import AsyncMobilerun
from mobilerun_sdk import APIStatusError

import mobilerun.cli.mailbox as mailbox_cli
import mobilerun.cli.phone_number as number_cli
import mobilerun.cli.proxy as proxy_cli
from mobilerun.cli.app import cli as app
from mobilerun.cli.base import safety

pytestmark = pytest.mark.usefixtures("no_cloud_login")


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


def patch_run(monkeypatch, run):
    context = AsyncMock()
    context.__aenter__.return_value = run
    for module in (number_cli, mailbox_cli, proxy_cli):
        monkeypatch.setattr(module, "AsyncMobilerun", lambda: context)


async def finish_checkout(run, pending, **kwargs):
    return await pending if hasattr(pending, "__await__") else pending


@pytest.mark.parametrize("resource", ["mailbox", "number"])
@pytest.mark.parametrize("as_json", [False, True])
def test_create_reports_scheduled_cancellation(monkeypatch, resource, as_json):
    status = "cancel_scheduled"
    if resource == "mailbox":
        row = NS(id="mail-1", address="a@example.test", status=status)
        sdk = NS(mailboxes=NS(create=AsyncMock(return_value=NS(data=row))))
        module = mailbox_cli
        expected = {"id": "mail-1", "address": "a@example.test", "status": status}
    else:
        row = NS(
            id="num-1",
            state=status,
            phone_number="+15550100",
            country_code="US",
            label=None,
            device_binding=None,
        )
        sdk = NS(
            numbers=NS(
                create=AsyncMock(
                    return_value=NS(data=NS(number_id="num-1", state="provisioning"))
                ),
                retrieve=AsyncMock(
                    side_effect=[
                        NS(data=NS(**(vars(row) | {"phone_number": None}))),
                        NS(data=row),
                    ]
                ),
            )
        )
        monkeypatch.setattr(asyncio, "sleep", AsyncMock())
        module = number_cli
        expected = {"id": "num-1", "phone_number": "+15550100", "status": status}
    sdk.with_options = Mock(return_value=sdk)
    monkeypatch.setattr(module, "AsyncMobilerun", lambda: AsyncMobilerun(client=sdk))

    args = [resource, "create", "--yes"]
    result = CliRunner().invoke(app, [*args, "--json"] if as_json else args)

    assert result.exit_code == 0, result.output
    if as_json:
        assert json.loads(result.stdout) == expected
    else:
        assert status in result.stdout
        assert "Created" not in result.stdout


def test_create_shows_api_422_reason(monkeypatch):
    # Mailbox creation has no country parameter and cannot hit this error.
    create = AsyncMock(
        side_effect=APIStatusError(
            "country is not available",
            response=httpx.Response(
                422, request=httpx.Request("POST", "https://fake.invalid")
            ),
            body={"code": "unsupported_country"},
        )
    )

    monkeypatch.setattr(number_cli, "checkout", finish_checkout)
    patch_run(monkeypatch, NS(phone_numbers=NS(create=create)))
    result = CliRunner().invoke(app, ["number", "create", "--yes", "--country", "US"])
    assert result.exit_code == 1
    assert "country is not available" in result.output.lower()
    create.assert_awaited_once()


@pytest.mark.parametrize("command", ["number create", "mailbox create"])
def test_included_only_never_retries_with_rent(monkeypatch, command):
    mutate = AsyncMock(
        side_effect=APIStatusError(
            "included capacity unavailable",
            response=httpx.Response(
                409, request=httpx.Request("POST", "https://example.test")
            ),
            body=None,
        )
    )
    prompt = AsyncMock(return_value=True)

    module = number_cli if command.startswith("number") else mailbox_cli
    family = "phone_numbers" if command.startswith("number") else "mailboxes"
    monkeypatch.setattr(module, "checkout", finish_checkout)
    patch_run(monkeypatch, NS(**{family: NS(create=mutate)}))
    monkeypatch.setattr(safety, "confirm_prompt_async", prompt)
    args = ["--country", "US"] if command.startswith("number") else []
    result = CliRunner().invoke(
        app, [*command.split(), *args, "--plan", "included_only", "--yes"]
    )
    assert result.exit_code == 1, result.output
    assert mutate.await_count == 1
    assert mutate.await_args.kwargs["billing_preference"] == "included_only"
    prompt.assert_not_awaited()


def test_number_create_json_refuses_without_country_lookup(monkeypatch):
    countries = AsyncMock(side_effect=AssertionError("unexpected country lookup"))
    monkeypatch.setattr(number_cli, "_countries", countries)

    result = TTYRunner(True, True, False).invoke(app, ["number", "create", "--json"])

    assert result.exit_code == 1
    assert "without confirmation; pass --yes" in result.stderr
    assert result.stdout == ""
    countries.assert_not_called()


@pytest.mark.parametrize("stdout_tty", [True, False])
def test_number_create_json_picker_runs_after_confirmation_on_stderr(
    monkeypatch, stdout_tty
):
    events = []

    async def confirm(message, *, default):
        events.append("confirm")
        return True

    async def countries(run):
        events.append("countries")
        return [NS(country="us", name="United States", in_stock=True)]

    async def pick(message, choices):
        events.append("pick")
        click.echo(message)
        return choices[0].value

    async def create(**kwargs):
        events.append("create")
        assert (
            kwargs["country"].upper() == "US" and kwargs["billing_preference"] == "rent"
        )
        return NS(id="num", state="active", phone_number="+15550100")

    monkeypatch.setattr(safety, "confirm_prompt_async", confirm)
    monkeypatch.setattr(number_cli, "_included_counts", AsyncMock(return_value=[2]))
    monkeypatch.setattr(number_cli, "select_prompt", pick)

    monkeypatch.setattr(number_cli, "_countries", countries)
    monkeypatch.setattr(number_cli, "checkout", finish_checkout)
    patch_run(
        monkeypatch,
        NS(
            phone_numbers=NS(create=create),
        ),
    )
    result = TTYRunner(True, stdout_tty, True).invoke(
        app, ["number", "create", "--plan", "rent", "--json"]
    )

    assert result.exit_code == 0, result.output
    assert events == ["confirm", "countries", "pick", "create"]
    assert "Choose a number country" in result.stderr
    assert json.loads(result.stdout) == {
        "id": "num",
        "status": "active",
        "phone_number": "+15550100",
    }
