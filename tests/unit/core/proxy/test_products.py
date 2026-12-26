import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mobilerun_core import (
    ConnectProxyRef,
    Socks5Proxy,
)

from mobilerun.clients.cloud.resources.proxies import Proxies
from mobilerun.core.proxy import (
    CloudFixedProxy,
    CloudRotatingProxy,
    CloudSocks5Proxy,
)


def test_products_convert_without_phone_or_purchase() -> None:
    first, rotating = ConnectProxyRef("first"), ConnectProxyRef("rotating")
    assert CloudFixedProxy(first).as_device_proxy() is first
    assert CloudRotatingProxy(rotating).as_device_proxy() is rotating


@pytest.mark.parametrize(
    ("kind", "expected"),
    [(CloudFixedProxy, ["dedicated", "shared"]), (CloudRotatingProxy, ["shared"])],
)
def test_catalogue_and_release_by_proxy_class(kind, expected, monkeypatch):
    from mobilerun.errors.cloud import CloudResourceNotFound

    rows = {
        resource_id: SimpleNamespace(
            id=resource_id,
            name=resource_id,
            country="de",
            status="active",
            type=product_type,
            billing_mode="included",
            password="private",
        )
        for resource_id, product_type in (
            ("dedicated", "dedicated_residential"),
            ("shared", "residential"),
        )
    }
    monkeypatch.setattr(
        Proxies,
        "list",
        AsyncMock(
            return_value=SimpleNamespace(
                items=list(rows.values()), pagination=SimpleNamespace(has_next=False)
            )
        ),
    )
    monkeypatch.setattr(
        Proxies,
        "retrieve",
        AsyncMock(side_effect=lambda resource_id: rows[resource_id]),
    )
    cancel = AsyncMock()
    monkeypatch.setattr(Proxies, "cancel", cancel)

    async def scenario():
        assert [row.ref.id async for row in kind.list()] == expected
        row = await kind.get("shared")
        assert row.ref.id == "shared"
        assert not hasattr(row, "password")
        if "dedicated" not in expected:
            with pytest.raises(CloudResourceNotFound) as error:
                await kind.get("dedicated")
            assert "Retrieve proxy failed (HTTP 404)" in str(error.value)
        assert [row async for row in CloudRotatingProxy.list(proxy_type="mobile")] == []
        await kind("shared").release()
        cancel.assert_awaited_once_with("shared")

    asyncio.run(scenario())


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
    buy = AsyncMock(side_effect=AssertionError("Rotating create must not purchase"))
    monkeypatch.setattr(Proxies, "buy", buy)

    async def scenario() -> None:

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
        monkeypatch.setattr(Proxies, "list", catalog)
        selected = await CloudRotatingProxy.create("DE")
        assert isinstance(selected, CloudRotatingProxy)
        assert selected.as_device_proxy() == ConnectProxyRef("active-de")
        assert [call.kwargs["page"] for call in catalog.await_args_list] == [1, 2]

    asyncio.run(scenario())
