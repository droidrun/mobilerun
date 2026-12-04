"""Select or buy Mobilerun Connect proxy capacity."""

import asyncio
from typing import ClassVar, Self

from mobilerun_core import AsyncDevice, ConnectProxyRef

from mobilerun.core.proxy.account import purchase_connect_proxy, release_connect_proxy
from mobilerun.core.proxy.base import Proxy
from mobilerun.errors.cloud import PaymentRequired
from mobilerun.models.billing import Billing
from mobilerun.models.checkout import CheckoutCallback
from mobilerun.models.proxy import ProxyProduct, ProxyProductType
from mobilerun.utils.checkout.presentation import CheckoutMode


class CloudFixedProxy(Proxy[ConnectProxyRef]):
    """Use a known Connect ID rather than an implicit country-based purchase."""

    _purchase_type: ClassVar[ProxyProductType] = "dedicated_residential"

    def __init__(
        self,
        ref: ConnectProxyRef,
        *,
        device: AsyncDevice | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(ref, device=device, name=name)
        self._owned = False

    @property
    def id(self) -> str:
        """The Connect proxy ID, not a credential."""
        return self.as_device_proxy().id

    @classmethod
    async def purchase(
        cls,
        country: str,
        *,
        device: AsyncDevice | None = None,
        name: str | None = None,
        product_name: str | None = None,
        billing: Billing | str | None = None,
        checkout: CheckoutMode = "error",
        payment_timeout: float = 600,
        on_checkout: CheckoutCallback | None = None,
    ) -> Self:
        """Buy a proxy (may charge); close releases it.

        If checkout is required, await ``PaymentRequired.wait_until_paid()``
        to receive the purchased extension without buying again.
        """
        # Validate the extension name before the paid request.
        proxy = cls(ConnectProxyRef("pending"), name=name, device=device)

        def finish(product: ProxyProduct) -> None:
            proxy._value = product.ref
            proxy._owned = True

        try:
            bought = await purchase_connect_proxy(
                country,
                proxy_type=cls._purchase_type,
                product_name=product_name,
                billing=billing,
                checkout=checkout,
                payment_timeout=payment_timeout,
                on_checkout=on_checkout,
            )
        except PaymentRequired as error:
            pending: PaymentRequired[ProxyProduct] = error
        else:
            finish(bought)
            return proxy

        async def resume(timeout: float) -> Self:
            if proxy._owned or proxy._closed:
                return proxy
            loop = asyncio.get_running_loop()
            deadline = loop.time() + timeout
            checkout_wait = asyncio.timeout_at(deadline)
            continuation_timed_out = False
            try:
                async with checkout_wait, proxy._lifecycle_lock:
                    if not proxy._owned and not proxy._closed:
                        try:
                            product = await pending.wait_until_paid(
                                deadline - loop.time()
                            )
                        except TimeoutError:
                            continuation_timed_out = True
                            raise
                        finish(product)
                    return proxy
            except TimeoutError:
                if continuation_timed_out or not checkout_wait.expired():
                    raise
                raise TimeoutError(
                    f"Timed out waiting for {pending.resource} {pending.resource_id}; check the dashboard."
                ) from None

        raise PaymentRequired[Self](pending.checkout, resume)

    async def on_close(self) -> None:
        if self._owned:
            await release_connect_proxy(self.id, billing=Billing.NO_COMMERCE)
            self._owned = False
