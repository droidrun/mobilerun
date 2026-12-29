"""Connect catalogue filters through the cloud proxy adapter."""

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mobilerun_sdk.types.connect.proxy_buy_response import ProxyBuyResponse
from mobilerun_sdk.types.connect.proxy_retrieve_response import ProxyRetrieveResponse

from mobilerun.clients.cloud.resources.proxies import Proxies
from mobilerun.clients.cloud.transport import client as connection
from mobilerun.core.proxy import list_connect_proxies


def test_buy_returns_retrieved_active_proxy_after_payment():
    fields = dict(
        id="proxy",
        country="us",
        createdAt="2026-01-01T00:00:00Z",
        host="host",
        name="name",
        password="password",
        port=1,
        type="residential",
        username="user",
    )
    pending = ProxyBuyResponse(
        **fields, status="pending_payment", paymentUrl="https://example.test/pay"
    )
    active = ProxyRetrieveResponse(**fields, status="active")
    client = SimpleNamespace(
        connect=SimpleNamespace(
            proxies=SimpleNamespace(
                buy=AsyncMock(return_value=pending),
                retrieve=AsyncMock(side_effect=[active, ConnectionError("extra read")]),
            )
        )
    )
    result = asyncio.run(Proxies(client=client).buy("us", on_checkout=lambda _: None))
    assert result.status == "active"


@pytest.mark.parametrize(
    "method,endpoint",
    [("list", "list"), ("retrieve", "retrieve"), ("cancel", "cancel")],
)
def test_proxy_reads_and_cancel_forward_to_sdk(method, endpoint) -> None:
    operation = AsyncMock(
        return_value=SimpleNamespace(items=[], model_copy=lambda **_: None)
    )
    client = SimpleNamespace(
        connect=SimpleNamespace(proxies=SimpleNamespace(**{endpoint: operation}))
    )
    resource = Proxies(client=client)

    async def run():
        if method == "list":
            await resource.list()
        elif method == "retrieve":
            await resource.retrieve("proxy")
        else:
            await resource.cancel("proxy")

    asyncio.run(run())
    operation.assert_awaited_once()


def test_catalogue_forwards_filters_across_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    list_page = AsyncMock(
        side_effect=[
            SimpleNamespace(items=[], pagination=SimpleNamespace(has_next=True)),
            SimpleNamespace(items=[], pagination=SimpleNamespace(has_next=False)),
        ]
    )
    client = SimpleNamespace(
        connect=SimpleNamespace(proxies=SimpleNamespace(list=list_page))
    )
    monkeypatch.setattr(
        connection, "cloud_client", lambda *a, **kw: nullcontext(client)
    )

    async def collect() -> None:
        async for _ in list_connect_proxies(country="de", proxy_type="residential"):
            pytest.fail("The fake catalogue has no products")

    asyncio.run(collect())

    assert [call.kwargs for call in list_page.await_args_list] == [
        {"page": 1, "page_size": 100, "country": "de", "type": ["residential"]},
        {"page": 2, "page_size": 100, "country": "de", "type": ["residential"]},
    ]


def test_proxy_list_forwards_sdk_request_options():
    response = SimpleNamespace(items=[])
    list_page = AsyncMock(return_value=response)
    client = SimpleNamespace(
        connect=SimpleNamespace(proxies=SimpleNamespace(list=list_page))
    )

    result = asyncio.run(
        Proxies(client=client).list(extra_query={"cursor": "next"}, timeout=1.5)
    )

    assert result is response
    list_page.assert_awaited_once_with(extra_query={"cursor": "next"}, timeout=1.5)
