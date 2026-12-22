"""Offline parity at the new mailbox and checkout boundaries."""

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import pytest
from click.testing import CliRunner
from mobilerun_core import AsyncMobilerun
from mobilerun_core.models.mailbox import MailboxMessage

from mobilerun import checkout
from mobilerun.errors import CloudError, PaymentOutcomeUnknown, PaymentRequired
from mobilerun.models import Checkout


@pytest.mark.parametrize("status", ["failed", "archived"])
def test_checkout_terminal_state_is_safe_and_does_not_delete(status):
    create = AsyncMock(return_value=NS(data=NS(id="m1", status=status, address=None)))
    delete = AsyncMock()
    retrieve = AsyncMock(return_value=NS(data=NS(id="m1", status=status, address=None)))
    sdk = NS(mailboxes=NS(create=create, retrieve=retrieve, delete=delete))
    sdk.with_options = Mock(return_value=sdk)

    async def run():
        async with AsyncMobilerun(client=sdk) as session:
            expected = CloudError if status == "archived" else PaymentOutcomeUnknown
            with pytest.raises(expected) as caught:
                await checkout(session, session.mailboxes.create())
            assert caught.value.resource_id == "m1"
            if status == "archived":
                assert caught.value.code == "payment_failed"
            else:
                assert callable(caught.value.wait_until_paid)

    asyncio.run(run())
    create.assert_awaited_once()
    delete.assert_not_awaited()


def test_resume_timeout_preserves_mailbox_and_id():
    pending = NS(id="m1", status="awaiting_payment", address=None)
    receipt = NS(
        id="m1",
        address=None,
        status="awaiting_payment",
        checkout_url="https://example.test/pay",
        checkout_expires_at=None,
    )
    create = AsyncMock(return_value=NS(data=pending))
    retrieve = AsyncMock(return_value=NS(data=receipt))
    delete = AsyncMock()
    sdk = NS(mailboxes=NS(create=create, retrieve=retrieve, delete=delete))
    sdk.with_options = Mock(return_value=sdk)

    async def run():
        async with AsyncMobilerun(client=sdk) as session:
            with pytest.raises(PaymentRequired) as caught:
                await checkout(session, session.mailboxes.create())
            with pytest.raises(TimeoutError, match="m1"):
                await caught.value.wait_until_paid(timeout=0)

    asyncio.run(run())
    create.assert_awaited_once()
    delete.assert_not_awaited()


@pytest.mark.parametrize("status", ["awaiting_payment", "provisioning", "active"])
def test_mailbox_checkout_only_hands_off_for_payment_status(status):
    from mobilerun_sdk.types.mailbox_retrieve_response import MailboxRetrieveResponse

    url = "https://example.test/pay"
    unpaid = status == "awaiting_payment"
    created = NS(id="m1", status=status, address=None, checkout_url=None)
    readback = MailboxRetrieveResponse.model_validate(
        {
            "data": {
                "id": "m1",
                "status": "awaiting_payment" if unpaid else "active",
                "address": None if unpaid else "work@example.test",
                "checkoutUrl": url,
                "billingMode": "rent",
                "cancelAtPeriodEnd": False,
                "createdAt": "2026-01-01T00:00:00Z",
                "inboundMessages": {"exhausted": False, "included": 10, "used": 0},
                "provider": "matix",
            }
        }
    )
    create = AsyncMock(return_value=NS(data=created))
    retrieve = AsyncMock(return_value=readback)
    sdk = NS(mailboxes=NS(create=create, retrieve=retrieve))
    sdk.with_options = Mock(return_value=sdk)

    async def run():
        async with AsyncMobilerun(client=sdk) as session:
            if unpaid:
                with pytest.raises(PaymentRequired) as caught:
                    await checkout(session, session.mailboxes.create())
                assert caught.value.checkout == Checkout(url, None, "mailbox", "m1")
            else:
                mailbox = await checkout(session, session.mailboxes.create())
                assert (mailbox.id, mailbox.address) == ("m1", "work@example.test")

    asyncio.run(run())
    create.assert_awaited_once()
    retrieve.assert_awaited_once_with("m1")


@pytest.mark.parametrize("populated", [False, True])
def test_cli_messages_text_and_json(monkeypatch, populated):
    import mobilerun.cli.mailbox as cli

    message = MailboxMessage(
        "msg",
        "a@example.com",
        True,
        "m1",
        "Hello",
        datetime(2026, 1, 1, tzinfo=UTC),
        "Your code",
    )
    item = NS(messages=AsyncMock(return_value=[message] if populated else []))
    connect = AsyncMock(return_value=item)

    @asynccontextmanager
    async def run():
        yield NS(mailboxes=NS(connect=connect))

    monkeypatch.setattr(cli, "AsyncMobilerun", run)
    result = CliRunner().invoke(cli.mailbox, ["messages", "m1", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    result = CliRunner().invoke(cli.mailbox, ["messages", "m1"])
    assert result.exit_code == 0, result.output
    if populated:
        assert data[0]["from_address"] == "a@example.com"
        assert data[0]["has_otp"] is True
        assert all(
            text in result.output for text in ("a@example.com", "Your code", "Hello")
        )
    else:
        assert data == []
        assert "messages" in result.output.lower()


def test_checkout_callback_timeout_reports_id_without_deleting(monkeypatch):
    pending = NS(id="m1", status="awaiting_payment", address=None)
    receipt = NS(
        id="m1",
        address=None,
        status="awaiting_payment",
        checkout_url="https://example.test/pay",
        checkout_expires_at=None,
    )
    create = AsyncMock(return_value=NS(data=pending))
    delete = AsyncMock()
    sdk = NS(
        mailboxes=NS(
            create=create,
            retrieve=AsyncMock(return_value=NS(data=receipt)),
            delete=delete,
        )
    )
    sdk.with_options = Mock(return_value=sdk)

    async def callback(_):
        loop = asyncio.get_running_loop()
        time = loop.time
        monkeypatch.setattr(loop, "time", lambda: time() + 2)
        await asyncio.Event().wait()

    async def run():
        async with AsyncMobilerun(client=sdk) as session:
            with pytest.raises(PaymentOutcomeUnknown, match="m1"):
                await checkout(
                    session,
                    session.mailboxes.create(),
                    on_checkout=callback,
                    timeout=1,
                )

    asyncio.run(run())
    create.assert_awaited_once()
    delete.assert_not_awaited()
