"""The bound numbers adapter borrows clients and opens fresh ones for resume."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from mobilerun.clients.cloud import numbers
from mobilerun.errors import BillingRequired, PaymentRequired
from mobilerun.models.billing import Billing


def test_bound_number_checks_billing_before_using_sdk():
    endpoint = AsyncMock()
    client = NS(numbers=NS(messages=NS(send=endpoint)))
    with pytest.raises(BillingRequired) as raised:
        asyncio.run(
            numbers.Numbers(client=client, billing="included").send("n", "t", "b")
        )
    assert raised.value.needed is Billing.PAID
    endpoint.assert_not_called()


def test_number_payment_resume_opens_a_fresh_owned_client(monkeypatch):
    checkout_url = "https://example.test/checkout"
    ready = NS(data=NS(state="active", checkout_url=None))
    created = NS(
        data=NS(number_id="n", state="awaiting_payment", checkout_url=checkout_url)
    )
    events = []

    @asynccontextmanager
    async def open_client(api_key, base_url, *, billing):
        events.append(("open", api_key, base_url))
        try:
            yield NS(
                numbers=NS(
                    create=AsyncMock(return_value=created),
                    retrieve=AsyncMock(return_value=ready),
                )
            )
        finally:
            events.append("close")

    async def run():
        adapter = numbers.Numbers(
            api_key="fake", base_url="https://example.test", billing=Billing.PAID
        )
        with pytest.raises(PaymentRequired) as raised:
            await adapter.create()
        assert events[-1] == "close"
        assert raised.value.checkout.resource_id == "n"
        assert await raised.value.wait_until_paid() is ready

    from mobilerun.clients.cloud import client

    monkeypatch.setattr(client, "cloud_client", open_client)
    asyncio.run(run())
    assert events == [("open", "fake", "https://example.test"), "close"] * 2
