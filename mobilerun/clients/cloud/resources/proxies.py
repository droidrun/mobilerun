"""SDK operations for Mobilerun Connect proxies."""

from functools import partial
from typing import Literal, TypedDict, Unpack

from mobilerun_sdk import AsyncMobilerun
from mobilerun_sdk.types.connect.proxy_buy_response import ProxyBuyResponse
from mobilerun_sdk.types.connect.proxy_list_params import ProxyListParams
from mobilerun_sdk.types.connect.proxy_list_response import ProxyListResponse
from mobilerun_sdk.types.connect.proxy_retrieve_response import ProxyRetrieveResponse

from mobilerun.clients.cloud.billing.checkout import PaymentFlow
from mobilerun.clients.cloud.billing.policy import validate_create_params
from mobilerun.clients.cloud.resources.base import CloudResource
from mobilerun.models.billing import Billing
from mobilerun.models.checkout import CheckoutCallback, PaymentSnapshot
from mobilerun.utils.checkout.presentation import CheckoutMode, checkout_callback


class BuyParams(TypedDict, total=False):
    name: str


class Proxies(CloudResource):
    """Operate on the Connect proxies of one cloud account."""

    async def list(
        self,
        *,
        billing: Billing | str | None = None,
        included_only: bool = False,
        **params: Unpack[ProxyListParams],
    ) -> ProxyListResponse:
        """List one proxy page, optionally filtering items without changing pagination."""
        mode = self._authorize("Proxies.list", billing)
        async with self._request("Proxies.list", mode) as sdk:
            response = await sdk.connect.proxies.list(**params)
        if included_only:
            return response.model_copy(
                update={
                    "items": [
                        item
                        for item in response.items
                        if item.billing_mode == "included"
                    ]
                }
            )
        return response

    async def retrieve(
        self, id: str, *, billing: Billing | str | None = None
    ) -> ProxyRetrieveResponse:
        """Retrieve a proxy."""
        mode = self._authorize("Proxies.retrieve", billing)
        async with self._request("Proxies.retrieve", mode) as sdk:
            return await sdk.connect.proxies.retrieve(id)

    async def cancel(self, id: str, *, billing: Billing | str | None = None) -> None:
        """Cancel a Connect proxy and release its provisioning."""
        mode = self._authorize("Proxies.cancel", billing)
        async with self._request("Proxies.cancel", mode) as sdk:
            await sdk.connect.proxies.cancel(id)

    async def buy(
        self,
        country: str,
        *,
        billing: Billing | str | None = None,
        type: Literal["dedicated_residential", "residential", "mobile"] = "residential",
        on_checkout: CheckoutCallback | None = None,
        checkout: CheckoutMode = "error",
        payment_timeout: float = 600,
        **params: Unpack[BuyParams],
    ) -> ProxyBuyResponse:
        """Purchase Connect proxy capacity or hand off checkout for the new proxy."""
        mode = self._authorize("Proxies.buy", billing)
        on_checkout = checkout_callback(checkout, on_checkout)
        validate_create_params(params)
        unknown = params.keys() - BuyParams.__annotations__.keys()
        if unknown:
            raise TypeError(
                f"Unexpected purchase options: {', '.join(sorted(unknown))}"
            )
        async with self._request("Proxies.buy", mode) as sdk:
            response = await sdk.connect.proxies.buy(
                country=country, type=type, **params
            )
            await self._payment_flow(sdk, response.id).wait_for_payment(
                PaymentSnapshot(response.status, response.payment_url),
                resume=partial(self._resume_checkout, response.id),
                on_checkout=on_checkout,
                timeout=payment_timeout,
            )
            return response

    async def _resume_checkout(
        self, proxy_id: str, timeout: float
    ) -> ProxyRetrieveResponse:
        mode = self._authorize("Proxies.resume_checkout", Billing.NO_COMMERCE)
        async with self._request("Proxies.resume_checkout", mode) as sdk:
            await self._payment_flow(sdk, proxy_id).wait_until_active(timeout=timeout)
            return await sdk.connect.proxies.retrieve(proxy_id)

    @staticmethod
    def _payment_flow(sdk: AsyncMobilerun, proxy_id: str) -> PaymentFlow:
        async def fetch() -> PaymentSnapshot:
            data = await sdk.connect.proxies.retrieve(proxy_id)
            return PaymentSnapshot(data.status, data.payment_url)

        return PaymentFlow(
            "Connect proxy", proxy_id, fetch, preparing=frozenset({"checking"})
        )
