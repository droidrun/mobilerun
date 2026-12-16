import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mobilerun_core import ConnectProxyRef

from mobilerun.clients.cloud.resources.proxies import Proxies
from mobilerun.core.proxy import CloudFixedProxy, CloudRotatingProxy
from tests.support.devices import fake_device


@pytest.mark.parametrize("kind", [CloudFixedProxy, CloudRotatingProxy])
def test_resource_requires_ref_and_never_purchases(kind, monkeypatch):
    buy = AsyncMock()
    cancel = AsyncMock()
    monkeypatch.setattr(Proxies, "buy", buy)
    monkeypatch.setattr(Proxies, "cancel", cancel)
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


def test_select_returns_bound_extension_and_forwards_client(monkeypatch):
    client = object()
    seen = []

    async def listing(**kwargs):
        seen.append(kwargs)
        yield SimpleNamespace(
            ref=ConnectProxyRef("id"), status="active", type="residential", country="de"
        )

    monkeypatch.setattr(CloudRotatingProxy, "list", listing)

    async def run():
        async with fake_device() as device:
            proxy = await CloudRotatingProxy.create(
                " DE ", client=client, device=device, name="rotation"
            )
            proxy.check_bind(device, native=False)
            return proxy

    result = asyncio.run(run())
    assert isinstance(result, CloudRotatingProxy)
    assert result.name == "rotation"
    assert result.as_device_proxy() == ConnectProxyRef("id")
    assert seen == [{"country": "de", "proxy_type": "residential", "client": client}]


def test_select_raises_when_no_active_match(monkeypatch):
    async def listing(**kwargs):
        yield SimpleNamespace(
            ref=ConnectProxyRef("ended"),
            status="ended",
            type="residential",
            country="de",
        )

    monkeypatch.setattr(CloudRotatingProxy, "list", listing)
    with pytest.raises(LookupError, match="No active residential"):
        asyncio.run(CloudRotatingProxy.create("de"))
