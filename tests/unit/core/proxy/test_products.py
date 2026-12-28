import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mobilerun_core import (
    ConnectProxyRef,
    Socks5Proxy,
)

from mobilerun.core.proxy import select_rotating_proxy, socks5_from_url


def test_socks5_url_credentials_are_opaque(caplog: pytest.LogCaptureFixture) -> None:
    url = "socks5://canary-user:canary%40password@example.test:1080"
    with caplog.at_level(logging.DEBUG):
        value = socks5_from_url(url)
        assert isinstance(value, Socks5Proxy)
        assert (value.host, value.port) == ("example.test", 1080)
        assert value.user is not None and value.user.reveal() == "canary-user"
        assert (
            value.password is not None and value.password.reveal() == "canary@password"
        )
        with pytest.raises(ValueError) as caught:
            socks5_from_url(url.replace("1080", "bad"))
    for secret in ("canary-user", "canary%40password", "canary@password"):
        assert secret not in repr((value, caught.value)) + caplog.text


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
        selected = await select_rotating_proxy("DE")
        assert selected == ConnectProxyRef("active-de")
        assert [call.kwargs["page"] for call in catalog.await_args_list] == [1, 2]

    asyncio.run(scenario())


@pytest.mark.anyio
async def test_proxy_resume_returns_purchased_product(monkeypatch):
    from mobilerun.clients.cloud.resources.proxies import Proxies
    from mobilerun.core.proxy import purchase_connect_proxy
    from mobilerun.errors import PaymentRequired
    from mobilerun.models import Checkout
    from mobilerun.models.proxy import ProxyProduct

    resume = AsyncMock(
        return_value=SimpleNamespace(
            id="proxy",
            name="work",
            country="us",
            status="active",
            type="residential",
            billing_mode="rent",
        )
    )
    pending = PaymentRequired(
        Checkout("https://checkout.test", None, "proxy", "proxy"), resume
    )
    buy = AsyncMock(side_effect=pending)
    monkeypatch.setattr(Proxies, "buy", buy)
    with pytest.raises(PaymentRequired) as caught:
        await purchase_connect_proxy("US")
    product = await caught.value.wait_until_paid(timeout=5)
    assert product == ProxyProduct(
        ConnectProxyRef("proxy"), "work", "us", "active", "residential", "rent"
    )
    resume.assert_awaited_once_with(5)
    buy.assert_awaited_once()
