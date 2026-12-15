"""Use or create Mobilerun Connect proxy capacity."""

import asyncio
from collections.abc import Generator
from typing import Any, ClassVar, Self

from mobilerun_core import AsyncDevice, ConnectProxyRef

from mobilerun.clients.cloud.billing.checkout import PaymentFlow
from mobilerun.clients.cloud.resources.proxies import Proxies
from mobilerun.clients.cloud.transport.client import AsyncMobilerun
from mobilerun.core.proxy.account import (
    _account_call,
    purchase_connect_proxy,
    release_connect_proxy,
)
from mobilerun.core.proxy.base import Proxy
from mobilerun.errors import ExtensionClosed, InvalidParameter, PaymentRequired
from mobilerun.models.checkout import CheckoutCallback, PaymentSnapshot
from mobilerun.models.proxy import ProxyProduct, ProxyProductType
from mobilerun.utils.checkout.presentation import CheckoutMode, checkout_callback


class CloudFixedProxy(Proxy[ConnectProxyRef]):
    """Wrap an existing proxy or await creation of owned capacity."""

    is_cloud = True
    _purchase_type: ClassVar[ProxyProductType] = "dedicated_residential"

    def __init__(
        self,
        ref: str | ConnectProxyRef | None = None,
        *,
        country: str | None = None,
        client: AsyncMobilerun | None = None,
        device: AsyncDevice | None = None,
        name: str | None = None,
        product_name: str | None = None,
        keep: bool = False,
        checkout: CheckoutMode = "error",
        payment_timeout: float = 600,
        on_checkout: CheckoutCallback | None = None,
    ) -> None:
        if ref is not None and country is not None:
            raise InvalidParameter("proxy", "supply either an ID or a country")
        value = ConnectProxyRef(ref) if isinstance(ref, str) else ref
        super().__init__(value or ConnectProxyRef("pending"), device=device, name=name)
        self._has_ref = value is not None
        self._country = country
        self._client = client
        self._product_name = product_name
        self._keep = keep
        self._checkout = checkout
        self._payment_timeout = payment_timeout
        self._on_checkout = on_checkout
        self._owned = False
        self._ready_for_use = value is not None
        self._pending: PaymentRequired[ProxyProduct] | None = None

    @property
    def id(self) -> str:
        """The Connect proxy ID, not a credential."""
        if not self._has_ref:
            raise RuntimeError("Await the proxy before using it")
        return self._value.id

    def as_device_proxy(self) -> ConnectProxyRef:
        if not self._ready_for_use:
            raise RuntimeError("Proxy is not ready; await it before using it")
        return super().as_device_proxy()

    def __await__(self) -> Generator[Any, None, Self]:
        return self._ready().__await__()

    async def _ready(self) -> Self:
        async with self._lifecycle_lock:
            if self._closed:
                raise ExtensionClosed(f"Extension {self.name!r} is closed")
            if self._ready_for_use:
                return self
            if self._pending is not None:
                raise PaymentRequired(self._pending.checkout, self.wait_until_paid)
            if self._has_ref:
                state = await self._payment_state()
                flow = PaymentFlow(
                    "Connect proxy",
                    self.id,
                    self._payment_state,
                    preparing=frozenset({"checking"}),
                )
                state = await flow.wait_for_payment(
                    state,
                    resume=self.wait_until_paid,
                    on_checkout=checkout_callback(self._checkout, self._on_checkout),
                    timeout=self._payment_timeout,
                )
                initial: PaymentSnapshot | None = state

                async def fetch() -> PaymentSnapshot:
                    nonlocal initial
                    if initial is not None:
                        snapshot, initial = initial, None
                        return snapshot
                    return await self._payment_state()

                await PaymentFlow(
                    "Connect proxy", self.id, fetch, preparing=flow.preparing
                ).wait_until_active(timeout=self._payment_timeout)
                self._ready_for_use = True
                return self
            if self._country is None:
                raise InvalidParameter(
                    "country", "required when no proxy ID is supplied"
                )
            try:
                product = await purchase_connect_proxy(
                    self._country,
                    client=self._client,
                    proxy_type=self._purchase_type,
                    product_name=self._product_name,
                    checkout=self._checkout,
                    payment_timeout=self._payment_timeout,
                    on_checkout=self._on_checkout,
                    _on_created=self._remember_created,
                )
            except PaymentRequired as error:
                self._remember_created(error.checkout.resource_id)
                self._pending = error
            else:
                self._value = product.ref
                self._has_ref = self._owned = True
                self._ready_for_use = True
                return self
            raise PaymentRequired(self._pending.checkout, self.wait_until_paid)

    def _remember_created(self, resource_id: str) -> None:
        self._value = ConnectProxyRef(resource_id)
        self._has_ref = self._owned = True

    async def _payment_state(self) -> PaymentSnapshot:
        data = await _account_call(Proxies(client=self._client).retrieve(self.id))
        return PaymentSnapshot(data.status, data.payment_url)

    async def wait_until_paid(self, timeout: float = 600) -> Self:
        pending = self._pending
        if self._ready_for_use or self._closed:
            return self
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        checkout_wait = asyncio.timeout_at(deadline)
        continuation_timed_out = False
        try:
            async with checkout_wait, self._lifecycle_lock:
                if not self._ready_for_use and not self._closed:
                    try:
                        if pending is not None:
                            product = await pending.wait_until_paid(
                                deadline - loop.time()
                            )
                            self._value = product.ref
                        else:
                            await PaymentFlow(
                                "Connect proxy",
                                self.id,
                                self._payment_state,
                                preparing=frozenset({"checking"}),
                            ).wait_until_active(timeout=deadline - loop.time())
                    except TimeoutError:
                        continuation_timed_out = True
                        raise
                    self._ready_for_use = True
                return self
        except TimeoutError:
            if continuation_timed_out or not checkout_wait.expired():
                raise
            raise TimeoutError(
                f"Timed out waiting for Connect proxy {self.id}; check the dashboard."
            ) from None

    async def on_close(self) -> None:
        if self._owned and not self._keep:
            await release_connect_proxy(self.id, client=self._client)
            self._owned = False
