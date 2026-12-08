import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mobilerun_core import (
    ConnectProxyRef,
    Socks5Proxy,
)

from mobilerun.core.proxy import (
    CloudFixedProxy,
    CloudRotatingProxy,
    CloudSocks5Proxy,
)
from mobilerun.errors.cloud import BillingRequired
from mobilerun.models.billing import Billing


def test_products_convert_without_phone_or_purchase() -> None:
    first, rotating = ConnectProxyRef("first"), ConnectProxyRef("rotating")
    assert CloudFixedProxy(first).as_device_proxy() is first
    assert CloudRotatingProxy(rotating).as_device_proxy() is rotating


def test_socks5_url_credentials_are_opaque(caplog: pytest.LogCaptureFixture) -> None:
    url = "socks5://canary-user:canary%40password@example.test:1080"
    with caplog.at_level(logging.DEBUG):
        product = CloudSocks5Proxy.from_url(url)
        value = product.as_device_proxy()
        assert isinstance(value, Socks5Proxy)
        assert (value.host, value.port) == ("example.test", 1080)
        assert value.user is not None and value.user.reveal() == "canary-user"
        assert (
            value.password is not None and value.password.reveal() == "canary@password"
        )
        with pytest.raises(ValueError) as caught:
            CloudSocks5Proxy.from_url(url.replace("1080", "bad"))
    for secret in ("canary-user", "canary%40password", "canary@password"):
        assert secret not in repr((product, value, caught.value)) + caplog.text


def test_rotating_selects_active_matching_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        from mobilerun.core.proxy import account

        row = dict(
            name="Label",
            country="de",
            status="active",
            type="residential",
            billing_mode="included",
        )
        catalog = AsyncMock(
            side_effect=[
                SimpleNamespace(
                    items=[
                        SimpleNamespace(id="ended-de", **(row | {"status": "ended"}))
                    ],
                    pagination=SimpleNamespace(has_next=True),
                ),
                SimpleNamespace(
                    items=[
                        SimpleNamespace(id="active-us", **(row | {"country": "us"})),
                        SimpleNamespace(id="active-de", **row),
                    ],
                    pagination=SimpleNamespace(has_next=False),
                ),
            ]
        )
        monkeypatch.setattr(account.Proxies, "list", catalog)
        selected = await CloudRotatingProxy.select("DE", billing=Billing.NO_COMMERCE)
        assert selected.as_device_proxy() == ConnectProxyRef("active-de")
        assert [call.kwargs["page"] for call in catalog.await_args_list] == [1, 2]

    asyncio.run(scenario())


def test_only_purchased_proxy_is_released_on_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        from mobilerun.core.proxy import account

        purchase = AsyncMock(
            return_value=SimpleNamespace(
                id="bought",
                name="My proxy",
                country="de",
                status="active",
                type="dedicated_residential",
                billing_mode=None,
            )
        )
        release = AsyncMock()
        monkeypatch.setattr(account.Proxies, "buy", purchase)
        monkeypatch.setattr(account.Proxies, "cancel", release)
        await CloudFixedProxy(ConnectProxyRef("borrowed")).close()
        owned = await CloudFixedProxy.purchase("de", name="german_proxy")
        assert owned.as_device_proxy() == ConnectProxyRef("bought")
        assert owned.name == "german_proxy"
        await owned.close()
        await owned.close()
        assert [call.args for call in release.await_args_list] == [("bought",)]
        assert purchase.await_count == 1
        assert purchase.await_args is not None
        assert purchase.await_args.kwargs["type"] == "dedicated_residential"
        product = await account.purchase_connect_proxy("de")
        assert product.ref == ConnectProxyRef("bought")

    asyncio.run(scenario())


def test_no_commerce_blocks_before_sdk_access(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        from mobilerun.clients.cloud.transport import client as connection

        client = AsyncMock()
        monkeypatch.setattr(connection, "cloud_client", client)
        with pytest.raises(BillingRequired):
            await CloudFixedProxy.purchase("de", billing=Billing.NO_COMMERCE)
        client.assert_not_called()

    asyncio.run(scenario())
