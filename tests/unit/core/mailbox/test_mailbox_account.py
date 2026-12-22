"""Mailbox CLI uses core handles and framework billing only for purchases."""

import asyncio
import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner


class FakeRun:
    def __init__(self, mailboxes, client=None):
        self.mailboxes = mailboxes
        self.client = client

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass


def test_create_uses_one_sdk_create_with_requested_plan(monkeypatch):
    cli = importlib.import_module("mobilerun.cli.mailbox")
    item = SimpleNamespace(id="m1", status="active", address="a@example.com")
    create = AsyncMock(return_value=item)
    mailboxes = SimpleNamespace(create=create, connect=AsyncMock(return_value=item))
    run = FakeRun(mailboxes)
    monkeypatch.setattr(cli, "AsyncMobilerun", lambda: run)

    async def checkout(run_arg, pending, **kwargs):
        assert run_arg is run
        return await pending

    monkeypatch.setattr(cli, "checkout", checkout)
    result = CliRunner().invoke(
        cli.mailbox, ["create", "--yes", "--plan", "rent", "--json"]
    )
    assert result.exit_code == 0, result.output
    create.assert_awaited_once_with(billing_preference="rent")
    mailboxes.connect.assert_not_awaited()
    assert "a@example.com" in result.output


def test_create_without_confirmation_does_not_allocate(monkeypatch):
    cli = importlib.import_module("mobilerun.cli.mailbox")
    create = AsyncMock()
    monkeypatch.setattr(
        cli, "AsyncMobilerun", lambda: FakeRun(SimpleNamespace(create=create))
    )
    result = CliRunner().invoke(cli.mailbox, ["create", "--plan", "rent"], input="n\n")
    assert result.exit_code != 0
    create.assert_not_awaited()


def test_included_capacity_uses_borrowed_client():
    from mobilerun.clients.cloud.billing.mailboxes import included_available

    sdk = SimpleNamespace(
        mailboxes=SimpleNamespace(
            capacity=AsyncMock(
                return_value=SimpleNamespace(
                    data=SimpleNamespace(status="included", remaining=3)
                )
            )
        )
    )
    assert asyncio.run(included_available(FakeRun(None, sdk))) == 3
    sdk.mailboxes.capacity.assert_awaited_once()


def test_payment_resume_waits_for_address_on_same_mailbox(monkeypatch):
    from mobilerun_core.models.mailbox import MailboxProduct
    from mobilerun_core.resources.mailbox import CloudMailbox

    from mobilerun import checkout
    from mobilerun.errors import PaymentRequired

    def handle(status, address):
        return CloudMailbox._from_api(None, MailboxProduct("m1", address, status))

    pending = handle("awaiting_payment", None)
    active_without_address = handle("active", None)
    ready = handle("active", "a@example.com")
    connect = AsyncMock(side_effect=[active_without_address, ready])
    create = AsyncMock(return_value=pending)
    receipt = SimpleNamespace(
        status="awaiting_payment",
        checkout_url="https://example.test/pay",
        checkout_expires_at=None,
    )
    sdk = SimpleNamespace(
        mailboxes=SimpleNamespace(
            retrieve=AsyncMock(return_value=SimpleNamespace(data=receipt))
        )
    )
    run = FakeRun(SimpleNamespace(create=create, connect=connect), sdk)
    monkeypatch.setattr(
        "mobilerun.clients.cloud.billing.checkout.asyncio.sleep", AsyncMock()
    )

    async def exercise():
        with pytest.raises(PaymentRequired) as caught:
            await checkout(run, run.mailboxes.create())
        assert caught.value.checkout.resource_id == "m1"
        assert await caught.value.wait_until_paid(1) is ready

    asyncio.run(exercise())
    create.assert_awaited_once_with()
    assert [call.args for call in connect.await_args_list] == [("m1",), ("m1",)]
