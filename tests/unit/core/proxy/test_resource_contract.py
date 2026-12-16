import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mobilerun_core import ConnectProxyRef

from mobilerun.core.proxy import CloudFixedProxy, CloudRotatingProxy, account


@pytest.mark.parametrize("kind", [CloudFixedProxy, CloudRotatingProxy])
def test_resource_requires_ref_and_never_purchases(kind, monkeypatch):
    buy = AsyncMock()
    cancel = AsyncMock()
    monkeypatch.setattr(account.Proxies, "buy", buy)
    monkeypatch.setattr(account.Proxies, "cancel", cancel)
    with pytest.raises(TypeError):
        kind()
    with pytest.raises((ValueError, TypeError)):
        kind("")
    with pytest.raises(TypeError):
        kind(country="de")

    async def run():
        proxy = kind("existing")
        assert proxy.as_device_proxy() == ConnectProxyRef("existing")
        await proxy.close()
        buy.assert_not_awaited()
        cancel.assert_not_awaited()

    asyncio.run(run())


def test_select_returns_product_and_forwards_client(monkeypatch):
    client = object()
    seen = []

    async def listing(**kwargs):
        seen.append(kwargs)
        yield SimpleNamespace(
            ref=ConnectProxyRef("id"), status="active", type="residential", country="de"
        )

    monkeypatch.setattr(account, "list_connect_proxies", listing)
    result = asyncio.run(account.select_rotating_proxy(" DE ", client=client))
    assert result.ref.id == "id"
    assert seen == [{"country": "de", "proxy_type": "residential", "client": client}]


def test_select_raises_when_no_active_match(monkeypatch):
    async def listing(**kwargs):
        yield SimpleNamespace(
            ref=ConnectProxyRef("ended"),
            status="ended",
            type="residential",
            country="de",
        )

    monkeypatch.setattr(account, "list_connect_proxies", listing)
    with pytest.raises(LookupError, match="No active residential"):
        asyncio.run(account.select_rotating_proxy("de"))
