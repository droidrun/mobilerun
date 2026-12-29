"""Offline number input and checkout lifetime contracts."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from mobilerun.clients.cloud.resources.mailboxes import Mailboxes
from mobilerun.clients.cloud.resources.numbers import Numbers
from mobilerun.errors import InvalidParameter, PaymentRequired
from tests.support.cloud import REQUEST_DEFAULTS


def test_sms_and_country_values_are_forwarded_to_server():
    send = AsyncMock(return_value="sent")
    capacity = AsyncMock(return_value="capacity")
    endpoint = NS(messages=NS(send=send), capacity=capacity)
    adapter = Numbers(client=NS(numbers=endpoint))
    message = "x" * 1700
    assert asyncio.run(adapter.send("n", "+123", message)) == "sent"
    send.assert_awaited_once_with("n", to="+123", body=message)
    assert asyncio.run(adapter.capacity("NEW")) == "capacity"
    capacity.assert_awaited_once_with(country="NEW", **REQUEST_DEFAULTS)


@pytest.mark.parametrize("country", [None, 1])
@pytest.mark.parametrize("method", ["create", "capacity"])
def test_invalid_country_does_not_reach_sdk(country, method):
    endpoint = NS(create=AsyncMock(), capacity=AsyncMock())
    adapter = Numbers(client=NS(numbers=endpoint))
    with pytest.raises(InvalidParameter):
        asyncio.run(getattr(adapter, method)(country=country))
    endpoint.create.assert_not_awaited()
    endpoint.capacity.assert_not_awaited()


@pytest.mark.parametrize("method", ["retrieve", "delete", "messages", "send"])
@pytest.mark.parametrize("number_id", ["", " ", None, 12])
def test_invalid_id_does_not_reach_sdk(method, number_id):
    endpoint = NS(
        retrieve=AsyncMock(),
        delete=AsyncMock(),
        messages=NS(list=AsyncMock(), send=AsyncMock()),
    )
    adapter = Numbers(client=NS(numbers=endpoint))
    args = (number_id, "+123", "hello") if method == "send" else (number_id,)
    with pytest.raises(InvalidParameter):
        asyncio.run(getattr(adapter, method)(*args))
    endpoint.retrieve.assert_not_awaited()
    endpoint.delete.assert_not_awaited()
    endpoint.messages.list.assert_not_awaited()
    endpoint.messages.send.assert_not_awaited()


@pytest.mark.parametrize(
    "to,text",
    [
        (None, "hello"),
        ("+123", None),
    ],
)
def test_invalid_sms_does_not_reach_sdk(to, text):
    send = AsyncMock()
    with pytest.raises(InvalidParameter):
        asyncio.run(
            Numbers(client=NS(numbers=NS(messages=NS(send=send)))).send("n", to, text)
        )
    send.assert_not_awaited()


@pytest.mark.parametrize(
    "adapter_type, reads",
    [
        (Numbers, [("retrieve", "n"), ("retrieve", "n")]),
        (Mailboxes, [("retrieve", "n")]),
    ],
)
def test_payment_resume_opens_a_fresh_owned_client(monkeypatch, adapter_type, reads):
    from mobilerun.clients.cloud.transport import client

    events = []
    create = AsyncMock(
        return_value=NS(
            data=NS(
                number_id="n",
                id="n",
                state="awaiting_payment",
                status="awaiting_payment",
                checkout_url="https://example.test/checkout",
                checkout_expires_at=None,
            )
        )
    )
    delete = AsyncMock()

    async def retrieve(number_id, **kwargs):
        events.append(("retrieve", number_id))
        return NS(
            data=NS(
                state="active",
                status="active",
                address="ready@example.test",
                checkout_url=None,
                checkout_expires_at=None,
            )
        )

    @asynccontextmanager
    async def open_client(api_key, base_url):
        events.append(("open", api_key, base_url))
        try:
            endpoint = NS(create=create, retrieve=retrieve, delete=delete)
            yield NS(numbers=endpoint, mailboxes=endpoint)
        finally:
            events.append(("close",))

    monkeypatch.setattr(client, "cloud_client", open_client)

    async def run():
        adapter = adapter_type(api_key="fake", base_url="https://example.test")
        with pytest.raises(PaymentRequired) as raised:
            await adapter.create()
        assert events == [("open", "fake", "https://example.test"), ("close",)]
        assert raised.value.checkout.resource_id == "n"
        assert (await raised.value.wait_until_paid()).data.state == "active"

    asyncio.run(run())
    assert events == [
        ("open", "fake", "https://example.test"),
        ("close",),
        ("open", "fake", "https://example.test"),
        *reads,
        ("close",),
    ]
    create.assert_awaited_once_with()
    delete.assert_not_awaited()
