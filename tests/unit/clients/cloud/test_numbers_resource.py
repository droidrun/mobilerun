"""The bound numbers adapter borrows clients and opens fresh ones for resume."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import httpx
import pytest
from mobilerun_sdk import APIStatusError

from mobilerun.clients.cloud.billing import operations as operation_table
from mobilerun.clients.cloud.resources import numbers
from mobilerun.errors import (
    BillingRequired,
    IncludedCapacityUnavailable,
    PaymentRequired,
)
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


def test_renamed_number_create_label_renders_in_billing_error(monkeypatch):
    key = "Numbers.create"
    rows = dict(operation_table.OPERATIONS)
    rows[key] = replace(rows[key], label="Create phone number")
    monkeypatch.setattr(operation_table, "OPERATIONS", rows)

    adapter = numbers.Numbers(billing="no_commerce")
    with pytest.raises(BillingRequired, match="^Create phone number:"):
        asyncio.run(adapter.create())


def test_renamed_number_create_label_preserves_capacity_conflict(monkeypatch):
    key = "Numbers.create"
    rows = dict(operation_table.OPERATIONS)
    rows[key] = replace(rows[key], label="Create phone number")
    monkeypatch.setattr(operation_table, "OPERATIONS", rows)
    body = {"code": "included_capacity_unavailable"}
    response = httpx.Response(
        409, request=httpx.Request("POST", "https://sdk.test/v1/numbers"), json=body
    )
    create = AsyncMock(
        side_effect=APIStatusError("conflict", response=response, body=body)
    )
    adapter = numbers.Numbers(client=NS(numbers=NS(create=create)), billing="included")

    with pytest.raises(
        IncludedCapacityUnavailable, match="^Create phone number failed"
    ) as raised:
        asyncio.run(adapter.create())
    assert raised.value.code == "included_number_capacity"


def test_number_payment_resume_opens_a_fresh_owned_client(monkeypatch):
    checkout_url = "https://example.test/checkout"
    ready = NS(data=NS(state="active", checkout_url=None))
    created = NS(
        data=NS(number_id="n", state="awaiting_payment", checkout_url=checkout_url)
    )
    events = []
    create = AsyncMock(return_value=created)

    async def retrieve(number_id):
        events.append(("retrieve", number_id))
        return ready

    @asynccontextmanager
    async def open_client(api_key, base_url, *, billing):
        events.append(("open", api_key, base_url, billing))
        try:
            if billing is Billing.PAID:
                yield NS(numbers=NS(create=create))
            else:
                yield NS(numbers=NS(retrieve=retrieve))
        finally:
            events.append(("close", billing))

    async def run():
        adapter = numbers.Numbers(
            api_key="fake", base_url="https://example.test", billing=Billing.NO_COMMERCE
        )
        with pytest.raises(PaymentRequired) as raised:
            await adapter.create(billing=Billing.PAID)
        assert events[-1] == ("close", Billing.PAID)
        assert raised.value.checkout.resource_id == "n"
        assert await raised.value.wait_until_paid() is ready

    from mobilerun.clients.cloud.transport import client

    monkeypatch.setattr(client, "cloud_client", open_client)
    asyncio.run(run())
    assert events == [
        ("open", "fake", "https://example.test", Billing.PAID),
        ("close", Billing.PAID),
        ("open", "fake", "https://example.test", Billing.NO_COMMERCE),
        ("retrieve", "n"),
        ("retrieve", "n"),
        ("close", Billing.NO_COMMERCE),
    ]
    create.assert_awaited_once_with(billing_preference="included")
