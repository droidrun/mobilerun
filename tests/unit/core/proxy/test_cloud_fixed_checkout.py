"""A paid Connect proxy is purchased once, including when payment is resumed."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from mobilerun_core import AsyncMobilerun

from mobilerun import checkout
from mobilerun.errors import PaymentRequired


@pytest.mark.parametrize("resume", [False, True])
def test_fixed_purchase_checkout_never_repeats_purchase(monkeypatch, resume):
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())

    def row(status, url=None):
        return SimpleNamespace(
            id="pending-id",
            name="proxy",
            country="de",
            status=status,
            type="dedicated_residential",
            billing_mode=None,
            payment_url=url,
        )

    buy = AsyncMock(return_value=row("checking"))
    retrieve = AsyncMock(
        side_effect=[
            row("pending_payment", "https://example.test/checkout"),
            row("active"),
        ]
    )
    sdk = SimpleNamespace(
        connect=SimpleNamespace(
            proxies=SimpleNamespace(
                buy=buy,
                retrieve=retrieve,
                checkout=AsyncMock(
                    return_value=row("pending_payment", "https://example.test/checkout")
                ),
            )
        )
    )
    sdk.with_options = Mock(return_value=sdk)
    callback = AsyncMock()

    async def scenario():
        async with AsyncMobilerun(client=sdk) as run:
            pending = await run.proxies.create(
                country="DE", type="dedicated_residential"
            )
            if resume:
                with pytest.raises(PaymentRequired) as caught:
                    await checkout(run, pending)
                assert caught.value.checkout.resource_id == "pending-id"
                result = await caught.value.wait_until_paid(timeout=10)
            else:
                result = await checkout(run, pending, on_checkout=callback, timeout=10)
                callback.assert_awaited_once()
            assert (result.id, result.status) == ("pending-id", "active")

    asyncio.run(scenario())
    buy.assert_awaited_once()
    assert buy.await_args.kwargs["country"] == "DE"
    assert buy.await_args.kwargs["type"] == "dedicated_residential"
