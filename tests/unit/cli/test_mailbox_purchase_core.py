"""Mailbox CLI creates through core and hands the awaitable to checkout."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner

from mobilerun.cli import mailbox as mailbox_module
from mobilerun.cli.app import cli


@pytest.mark.parametrize("plan", [None, "rent", "included_only"])
def test_mailbox_create_forwards_only_supplied_plan(monkeypatch, plan):
    item = SimpleNamespace(id="mail-1", address="a@example.test", status="active")
    create = AsyncMock(return_value=item)
    run = SimpleNamespace(mailboxes=SimpleNamespace(create=create))

    @asynccontextmanager
    async def session():
        yield run

    async def checkout(run_arg, pending, **kwargs):
        assert run_arg is run
        return await pending

    monkeypatch.setattr(mailbox_module, "AsyncMobilerun", session)
    monkeypatch.setattr(mailbox_module, "checkout", checkout, raising=False)
    args = ["mailbox", "create", "--yes", "--json"]
    if plan:
        args += ["--plan", plan]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    create.assert_awaited_once_with(**({"billing_preference": plan} if plan else {}))


def test_mailbox_lost_response_reports_unknown_without_retry(monkeypatch):
    create = AsyncMock(side_effect=TimeoutError())
    run = SimpleNamespace(mailboxes=SimpleNamespace(create=create))

    @asynccontextmanager
    async def session():
        yield run

    monkeypatch.setattr(mailbox_module, "AsyncMobilerun", session)
    result = CliRunner().invoke(cli, ["mailbox", "create", "--yes", "--json"])
    assert result.exit_code != 0
    assert "Creation outcome unknown; check inventory before retrying." in result.stderr
    create.assert_awaited_once_with()
