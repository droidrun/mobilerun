"""SDK operations for Mobilerun Connect proxies."""

from typing import Literal, TypedDict, Unpack

from mobilerun_sdk import AsyncMobilerun
from mobilerun_sdk.types.connect.proxy_buy_response import ProxyBuyResponse
from mobilerun_sdk.types.connect.proxy_list_params import ProxyListParams
from mobilerun_sdk.types.connect.proxy_list_response import ProxyListResponse
from mobilerun_sdk.types.connect.proxy_retrieve_response import ProxyRetrieveResponse

from mobilerun.clients.cloud.payments import PaymentFlow
from mobilerun.clients.cloud.resource import CloudResource
from mobilerun.models.billing import Billing
from mobilerun.models.checkout import CheckoutCallback, PaymentSnapshot
from mobilerun.utils.checkout.presentation import CheckoutMode, checkout_callback


class BuyParams(TypedDict, total=False):
    name: str


class Proxies(CloudResource):
    """Operate on the Connect proxies of one cloud account."""

    async def list(
        self, *, included_only: bool = False, **params: Unpack[ProxyListParams]
    ) -> ProxyListResponse:
        """List one proxy page, optionally filtering items without changing pagination."""
        async with self._request("List proxies", Billing.NO_COMMERCE) as sdk:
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

    async def retrieve(self, id: str) -> ProxyRetrieveResponse:
        """Retrieve a proxy."""
        async with self._request("Retrieve proxy", Billing.NO_COMMERCE) as sdk:
            return await sdk.connect.proxies.retrieve(id)

    async def cancel(self, id: str) -> None:
        """Cancel a Connect proxy and release its provisioning."""
        async with self._request("Release proxy", Billing.NO_COMMERCE) as sdk:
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
        policy = self._billing_policy(billing)
        mode = policy.require(
            Billing.PAID, "Buy Connect proxy", invalid_operation="buy_proxy"
        )
        on_checkout = checkout_callback(checkout, on_checkout)
        policy.validate_create_params(params)
        unknown = params.keys() - BuyParams.__annotations__.keys()
        if unknown:
            raise TypeError(
                f"Unexpected purchase options: {', '.join(sorted(unknown))}"
            )
        async with self._client(mode) as sdk:
            with self._errors("Buy Connect proxy"):
                response = await sdk.connect.proxies.buy(
                    country=country, type=type, **params
                )
                proxy_id = response.id
                preparing = frozenset({"checking"})

                async def fetch(client: AsyncMobilerun) -> PaymentSnapshot:
                    data = await client.connect.proxies.retrieve(proxy_id)
                    return PaymentSnapshot(data.status, data.payment_url)

                async def resume(timeout: float) -> ProxyRetrieveResponse:
                    async with self._client(Billing.NO_COMMERCE) as client:
                        with self._errors("Retrieve proxy"):
                            await PaymentFlow(
                                "Connect proxy",
                                proxy_id,
                                lambda: fetch(client),
                                preparing=preparing,
                            ).wait_until_active(timeout=timeout)
                            return await client.connect.proxies.retrieve(proxy_id)

                await PaymentFlow(
                    "Connect proxy",
                    proxy_id,
                    lambda: fetch(sdk),
                    preparing=preparing,
                ).wait_for_payment(
                    PaymentSnapshot(response.status, response.payment_url),
                    resume=resume,
                    on_checkout=on_checkout,
                    timeout=payment_timeout,
                )
                return response
