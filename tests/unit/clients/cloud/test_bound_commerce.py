"""Checkout resumes without reusing or cancelling the original client's purchase."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, call

import pytest

from mobilerun.clients.cloud.resources import mailboxes, numbers, proxies
from mobilerun.clients.cloud.resources.base import CloudResource
from mobilerun.clients.cloud.transport import client as connection
from mobilerun.errors import PaymentRequired
from mobilerun.models.billing import Billing


@pytest.mark.parametrize("kind", ["mailbox", "number", "proxy"])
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
    number_create = AsyncMock(
        return_value=NS(
            data=NS(
                number_id="number", state="awaiting_payment", checkout_url=checkout_url
            )
        )
    )
    paid = NS(
        mailboxes=NS(create=create, delete=cancel),
        numbers=NS(create=number_create),
        connect=NS(proxies=NS(buy=buy, cancel=cancel)),
    )
    mailbox = NS(data=NS(status="active", checkout_url=None, checkout_expires_at=None))
    proxy = NS(status="active", payment_url=None)
    number = NS(data=NS(state="active", checkout_url=None))
    mailbox_retrieve = AsyncMock(side_effect=[create.return_value, mailbox, mailbox])
    proxy_retrieve = AsyncMock(side_effect=[buy.return_value, proxy, proxy])
    number_retrieve = AsyncMock(
        side_effect=[number_create.return_value, number, number]
    )
    read = NS(
        mailboxes=NS(retrieve=mailbox_retrieve),
        numbers=NS(retrieve=number_retrieve),
        connect=NS(proxies=NS(retrieve=proxy_retrieve)),
    )
    events = []
    authorizations = []
    original_authorize = CloudResource._authorize

    def record_authorize(self, key, billing=None, *, plan=None):
        authorizations.append((key, billing))
        return original_authorize(self, key, billing, plan=plan)

    @asynccontextmanager
    async def open_sdk(api_key, base_url, *, billing):
        events.append(("open", billing))
        try:
            yield paid if billing is Billing.PAID else read
        finally:
            events.append(("close", billing))

    monkeypatch.setattr(connection, "cloud_client", open_sdk)
    monkeypatch.setattr(CloudResource, "_authorize", record_authorize)
    monkeypatch.setattr(
        "mobilerun.clients.cloud.billing.checkout.asyncio.sleep", AsyncMock()
    )

    async def run():
        with pytest.raises(PaymentRequired) as error:
            if kind == "mailbox":
                await mailboxes.Mailboxes(billing=Billing.PAID).create()
            elif kind == "number":
                await numbers.Numbers(billing=Billing.PAID).create()
            else:
                await proxies.Proxies(billing=Billing.PAID).buy("US")
        assert events == [("open", Billing.PAID), ("close", Billing.PAID)]
        authorizations.clear()
        assert await error.value.wait_until_paid() is (
            mailbox if kind == "mailbox" else number if kind == "number" else proxy
        )

    asyncio.run(run())
    assert events[2:] == [("open", Billing.NO_COMMERCE), ("close", Billing.NO_COMMERCE)]
    if kind == "mailbox":
        assert authorizations == [("Mailboxes.resume_checkout", Billing.NO_COMMERCE)]
        assert mailbox_retrieve.await_args_list == [call("box")] * 3
        create.assert_awaited_once()
        buy.assert_not_awaited()
    elif kind == "number":
        assert authorizations == [("Numbers.resume_checkout", Billing.NO_COMMERCE)]
        assert number_retrieve.await_args_list == [call("number")] * 3
        number_create.assert_awaited_once()
    else:
        assert authorizations == [("Proxies.resume_checkout", Billing.NO_COMMERCE)]
        assert proxy_retrieve.await_args_list == [call("proxy")] * 3
        buy.assert_awaited_once()
        create.assert_not_awaited()
    cancel.assert_not_awaited()
