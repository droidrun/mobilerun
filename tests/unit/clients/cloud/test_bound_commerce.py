"""Checkout resumes without reusing or cancelling the original client's purchase."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from mobilerun.clients.cloud import client as connection
from mobilerun.clients.cloud import mailboxes, proxies
from mobilerun.errors import PaymentRequired
from mobilerun.models.billing import Billing


@pytest.mark.parametrize("kind", ["mailbox", "proxy"])
def test_checkout_resume_opens_a_read_only_client(monkeypatch, kind):
    checkout_url = "https://example.test/pay"
    cancel = AsyncMock()
    create = AsyncMock(
        return_value=NS(
            data=NS(
                id="box",
                status="awaiting_payment",
                checkout_url=checkout_url,
                checkout_expires_at=None,
            )
        )
    )
    buy = AsyncMock(
        return_value=NS(id="proxy", status="pending_payment", payment_url=checkout_url)
    )
    paid = NS(
        mailboxes=NS(create=create, delete=cancel),
        connect=NS(proxies=NS(buy=buy, cancel=cancel)),
    )
    mailbox = NS(data=NS(status="active", checkout_url=None, checkout_expires_at=None))
    proxy = NS(status="active", payment_url=None)
    read = NS(
        mailboxes=NS(retrieve=AsyncMock(return_value=mailbox)),
        connect=NS(proxies=NS(retrieve=AsyncMock(return_value=proxy))),
    )
    events = []

    @asynccontextmanager
    async def open_sdk(api_key, base_url, *, billing):
        events.append(("open", billing))
        try:
            yield paid if billing is Billing.PAID else read
        finally:
            events.append(("close", billing))

    monkeypatch.setattr(connection, "cloud_client", open_sdk)

    async def run():
        with pytest.raises(PaymentRequired) as error:
            if kind == "mailbox":
                await mailboxes.Mailboxes(billing=Billing.PAID).create()
            else:
                await proxies.Proxies(billing=Billing.PAID).buy("US")
        assert events == [("open", Billing.PAID), ("close", Billing.PAID)]
        assert await error.value.wait_until_paid() is (
            mailbox if kind == "mailbox" else proxy
        )

    asyncio.run(run())
    assert events[2:] == [("open", Billing.NO_COMMERCE), ("close", Billing.NO_COMMERCE)]
    cancel.assert_not_awaited()
