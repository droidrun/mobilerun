"""Purchase or use a fixed Mobilerun Connect proxy."""

import asyncio
from collections.abc import Callable
from typing import Self

from mobilerun_core import AsyncDevice

from mobilerun.clients.cloud.billing.checkout import PaymentFlow
from mobilerun.clients.cloud.resources.proxies import BuyParams, Proxies
from mobilerun.clients.cloud.transport.client import AsyncMobilerun
from mobilerun.core.proxy._connect import _CloudConnectProxy
from mobilerun.errors.cloud import PaymentRequired
from mobilerun.models.checkout import CheckoutCallback, PaymentSnapshot
from mobilerun.models.proxy import ProxyProductType
from mobilerun.utils.checkout.presentation import CheckoutMode
from mobilerun.utils.cloud.errors import account_call, resource_recovery


class CloudFixedProxy(_CloudConnectProxy):
    """Buy or wrap Connect proxies; catalogue reads cover all Connect types."""

    @classmethod
    async def create(
        cls,
        country: str,
        *,
        proxy_type: ProxyProductType = "residential",
        client: AsyncMobilerun | None = None,
        device: AsyncDevice | None = None,
        name: str | None = None,
        product_name: str | None = None,
        checkout: CheckoutMode = "error",
        payment_timeout: float = 600,
        on_checkout: CheckoutCallback | None = None,
        _on_created: Callable[[str], None] | None = None,
    ) -> Self:
        """Buy and wait for an active account proxy; this may incur charges."""
        if product_name is not None and "://" in product_name:
            raise ValueError("Use a display name, not a URL, for the proxy product")
        params: BuyParams = {}
        if product_name is not None:
            params["name"] = product_name
        proxies = Proxies(client=client)
        created_id: str | None = None
        loop = asyncio.get_running_loop()
        deadline = asyncio.timeout(None)

        def remember(proxy_id: str) -> None:
            nonlocal created_id
            created_id = proxy_id
            deadline.reschedule(loop.time() + payment_timeout)
            if _on_created is not None:
                _on_created(proxy_id)

        try:
            with resource_recovery("Connect proxy", lambda: created_id):
                async with deadline:
                    result = await account_call(
                        proxies.buy(
                            (
                                country.strip().lower()
                                if isinstance(country, str)
                                else country
                            ),
                            type=proxy_type,
                            checkout=checkout,
                            payment_timeout=payment_timeout,
                            on_checkout=on_checkout,
                            _on_created=remember,
                            **params,
                        )
                    )
                    proxy_id = result.id
                    if created_id is None:
                        remember(proxy_id)
                    if result.status != "active":

                        async def state() -> PaymentSnapshot:
                            row = await account_call(proxies.retrieve(proxy_id))
                            return PaymentSnapshot(row.status, row.payment_url)

                        await PaymentFlow(
                            "Connect proxy",
                            proxy_id,
                            state,
                            preparing=frozenset({"checking"}),
                        ).wait_until_active(timeout=payment_timeout)
                    return cls(proxy_id, client=client, device=device, name=name)
        except PaymentRequired as error:
            pending = error

            async def resume_pending(timeout: float) -> Self:
                with resource_recovery("Connect proxy", lambda: pending.resource_id):
                    async with asyncio.timeout(timeout):
                        row = await account_call(pending.wait_until_paid(timeout))
                        return cls(row.id, client=client, device=device, name=name)

        raise PaymentRequired(pending.checkout, resume_pending) from None
