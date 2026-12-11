"""SDK operations for Mobilerun Connect proxies."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TypedDict, Unpack

from mobilerun_sdk import AsyncMobilerun
from mobilerun_sdk.types.connect.country_list_response import Item as Country
from mobilerun_sdk.types.connect.proxy_buy_response import ProxyBuyResponse
from mobilerun_sdk.types.connect.proxy_list_response import ProxyListResponse
from mobilerun_sdk.types.connect.proxy_retrieve_response import ProxyRetrieveResponse

from mobilerun.clients.cloud.billing.checkout import PaymentFlow
from mobilerun.clients.cloud.resources.base import CloudResource
from mobilerun.clients.cloud.transport.request_options import RequestOptions
from mobilerun.errors.base import InvalidParameter
from mobilerun.models.checkout import CheckoutCallback, PaymentSnapshot
from mobilerun.models.proxy import ProxyProductType
from mobilerun.utils.checkout.presentation import CheckoutMode, checkout_callback
from mobilerun.utils.validation import (
    validate_id,
    validate_timeout,
)


class BuyParams(TypedDict, total=False):
    name: str


class ProxyListOptions(RequestOptions, total=False):
    country: str
    page: int
    page_size: int
    type: list[ProxyProductType]


class Proxies(CloudResource):
    """Operate on the Connect proxies of one cloud account."""

    async def countries(self, type: ProxyProductType | None = None) -> list[Country]:
        """Read all pages of the Connect coverage catalogue."""
        if type is not None and not isinstance(type, str):
            raise InvalidParameter("type", "use a string")
        items: list[Country] = []
        async with self._request("Proxies.countries") as sdk:
            page = 1
            while True:
                if type is None:
                    result = await sdk.connect.countries.list(page=page, page_size=100)
                else:
                    result = await sdk.connect.countries.list(
                        page=page, page_size=100, type=type
                    )
                items.extend(result.items)
                if not result.pagination.has_next:
                    return items
                page += 1

    async def list(
        self,
        *,
        included_only: bool = False,
        **params: Unpack[ProxyListOptions],
    ) -> ProxyListResponse:
        """List one proxy page, optionally filtering items without changing pagination."""
        if params.keys() - ProxyListOptions.__annotations__.keys():
            raise InvalidParameter("list options", "use supported proxy options")
        if "country" in params:
            self._country(params["country"])
        if not isinstance(included_only, bool):
            raise InvalidParameter("included_only", "use a boolean")
        for key in ("page", "page_size"):
            if key in params:
                if type(params[key]) is not int:
                    raise InvalidParameter(key, "use an integer")
        if "type" in params and (
            not isinstance(params["type"], list)
            or any(not isinstance(item, str) for item in params["type"])
        ):
            raise InvalidParameter("type", "use a list of supported proxy types")
        async with self._request("Proxies.list") as sdk:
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
        validate_id(id, "id")
        async with self._request("Proxies.retrieve") as sdk:
            return await sdk.connect.proxies.retrieve(id)

    async def cancel(self, id: str) -> None:
        """Cancel a Connect proxy and release its provisioning."""
        validate_id(id, "id")
        async with self._request("Proxies.cancel") as sdk:
            await sdk.connect.proxies.cancel(id)

    async def buy(
        self,
        country: str,
        *,
        type: ProxyProductType = "residential",
        on_checkout: CheckoutCallback | None = None,
        checkout: CheckoutMode = "error",
        payment_timeout: float = 600,
        _on_created: Callable[[str], None] | None = None,
        **params: Unpack[BuyParams],
    ) -> ProxyBuyResponse:
        """Purchase Connect proxy capacity or hand off checkout for the new proxy."""
        self._country(country)
        if not isinstance(type, str):
            raise InvalidParameter("type", "use a string")
        on_checkout = checkout_callback(checkout, on_checkout)
        validate_timeout(payment_timeout)
        if "name" in params and not isinstance(params["name"], str):
            raise InvalidParameter("name", "use a string")
        unknown = params.keys() - BuyParams.__annotations__.keys()
        if unknown:
            raise InvalidParameter("purchase options", "only name is supported")
        async with self._request("Proxies.buy") as sdk:
            response = await sdk.connect.proxies.buy(
                country=country, type=type, **params
            )
            if _on_created is not None:
                _on_created(response.id)
            observed: list[ProxyRetrieveResponse] = []
            state = await self._payment_flow(
                sdk, response.id, observed
            ).wait_for_payment(
                PaymentSnapshot(response.status, response.payment_url),
                resume=partial(self._resume_checkout, response.id),
                on_checkout=on_checkout,
                timeout=payment_timeout,
            )
            if state.status != response.status:
                return ProxyBuyResponse.model_validate(
                    observed[-1].model_dump(by_alias=True)
                )
            return response

    async def _resume_checkout(
        self, proxy_id: str, timeout: float
    ) -> ProxyRetrieveResponse:
        async with self._request("Proxies.resume_checkout") as sdk:
            await self._payment_flow(sdk, proxy_id).wait_until_active(timeout=timeout)
            return await sdk.connect.proxies.retrieve(proxy_id)

    @staticmethod
    def _country(value: object) -> None:
        if not isinstance(value, str):
            raise InvalidParameter("country", "use a string")

    @staticmethod
    def _payment_flow(
        sdk: AsyncMobilerun,
        proxy_id: str,
        observed: list[ProxyRetrieveResponse] | None = None,
    ) -> PaymentFlow:
        async def fetch() -> PaymentSnapshot:
            data = await sdk.connect.proxies.retrieve(proxy_id)
            if observed is not None:
                observed[:] = [data]
            return PaymentSnapshot(data.status, data.payment_url)

        return PaymentFlow(
            "Connect proxy", proxy_id, fetch, preparing=frozenset({"checking"})
        )
