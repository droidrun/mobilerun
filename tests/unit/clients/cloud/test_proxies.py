"""Connect catalogue filters through the cloud proxy adapter."""

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from mobilerun.clients.cloud import client as connection
from mobilerun.core.proxy import list_connect_proxies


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
