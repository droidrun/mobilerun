"""Account purchase checkout resumes to a credential-free product."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from mobilerun_core import ConnectProxyRef

from mobilerun.clients.cloud.resources.proxies import Proxies
from mobilerun.core.proxy import CloudFixedProxy
from mobilerun.errors.cloud import PaymentRequired
from mobilerun.models.checkout import Checkout


def test_create_deadline_preserves_proxy_id_during_checkout(monkeypatch):
    from mobilerun.clients.cloud.resources.proxies import Proxies

    async def buy(self, *args, **kwargs):
        kwargs["_on_created"]("pending-id")
        await asyncio.Event().wait()

    monkeypatch.setattr(Proxies, "buy", buy)

    async def exercise():
        with pytest.raises(TimeoutError, match="pending-id"):
            async with asyncio.timeout(1):
                await CloudFixedProxy.create("DE", payment_timeout=0.01)

    asyncio.run(exercise())


def test_purchase_checkout_resume_returns_product(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout = Checkout("https://example.test/checkout", None, "proxy", "pending-id")
    row = SimpleNamespace(
        id="pending-id",
        name="proxy",
        country="de",
        status="active",
        type="residential",
        billing_mode=None,
    )
    payment = AsyncMock(return_value=row)
    buy = AsyncMock(side_effect=PaymentRequired(checkout, payment))
    monkeypatch.setattr(Proxies, "buy", buy)

    async def scenario() -> None:
        with pytest.raises(PaymentRequired) as caught:
            await CloudFixedProxy.create("de")
        assert caught.value.checkout is checkout
        product = await caught.value.wait_until_paid(timeout=10)
        assert isinstance(product, CloudFixedProxy)
        assert product.as_device_proxy() == ConnectProxyRef("pending-id")
        buy.assert_awaited_once()
        payment.assert_awaited_once()

    asyncio.run(scenario())


def test_sdk_pending_purchase_without_callback_resumes() -> None:
    sdk = MagicMock()
    sdk.connect.proxies.buy = AsyncMock(
        return_value=SimpleNamespace(
            id="pending-id",
            status="pending_payment",
            payment_url="https://example.test/checkout",
        )
    )
    sdk.connect.proxies.retrieve = AsyncMock(
        return_value=SimpleNamespace(
            id="pending-id",
            name="proxy",
            country="de",
            status="active",
            type="residential",
            billing_mode=None,
            payment_url=None,
        )
    )

    async def scenario() -> None:
        with pytest.raises(PaymentRequired) as caught:
            await CloudFixedProxy.create("de", client=sdk)
        assert caught.value.checkout.resource_id == "pending-id"
        product = await caught.value.wait_until_paid(timeout=10)
        assert product.as_device_proxy() == ConnectProxyRef("pending-id")
        sdk.connect.proxies.buy.assert_awaited_once()

    asyncio.run(scenario())
