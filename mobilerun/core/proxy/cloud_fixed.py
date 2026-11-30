"""Select or buy Mobilerun Connect proxy capacity."""

from typing import ClassVar, Self

from mobilerun_core import AsyncDevice, ConnectProxyRef

from mobilerun.core.proxy.account import purchase_connect_proxy, release_connect_proxy
from mobilerun.core.proxy.base import Proxy
from mobilerun.models.billing import Billing
from mobilerun.models.checkout import CheckoutCallback
from mobilerun.models.proxy import ProxyProductType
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
        """Buy a proxy (may charge); close releases it. Pass a name for the extension, if any."""
        # Validate the extension name before the paid request.
        proxy = cls(ConnectProxyRef("pending"), name=name, device=device)
        bought = await purchase_connect_proxy(
            country,
            proxy_type=cls._purchase_type,
            product_name=product_name,
            billing=billing,
            checkout=checkout,
            payment_timeout=payment_timeout,
            on_checkout=on_checkout,
        )
        proxy._value = bought.ref
        proxy._owned = True
        return proxy

    async def on_close(self) -> None:
        if self._owned:
            await release_connect_proxy(self.id, billing=Billing.NO_COMMERCE)
            self._owned = False
