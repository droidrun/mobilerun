"""SDK operations for cloud phone numbers and their messages."""

from __future__ import annotations

import builtins
from datetime import datetime
from typing import Literal, TypedDict, Unpack, cast

import httpx
from mobilerun_sdk import AsyncMobilerun
from mobilerun_sdk._types import Body, Headers, NotGiven, Query
from mobilerun_sdk.types import (
    NumberCapacityResponse,
    NumberCountriesResponse,
    NumberCreateResponse,
    NumberDeleteResponse,
    NumberRetrieveResponse,
)
from mobilerun_sdk.types.number_create_params import NumberCreateParams
from mobilerun_sdk.types.number_list_response import Item as NumberItem
from mobilerun_sdk.types.numbers import MessageSendResponse as MessageSendResponse
from mobilerun_sdk.types.numbers.message_list_response import Item as MessageItem

from mobilerun.clients.cloud.payments import PaymentFlow
from mobilerun.clients.cloud.resource import CloudResource
from mobilerun.errors import (
    CloudAPIError,
    CloudConflict,
    IncludedCapacityUnavailable,
    PurchaseInProgress,
)
from mobilerun.models.billing import Billing, ResourcePlan
from mobilerun.models.checkout import Checkout, CheckoutCallback, PaymentSnapshot
from mobilerun.utils.checkout.presentation import CheckoutMode, checkout_callback
from mobilerun.utils.timestamps import to_api_timestamp


class NumberCreateOptions(TypedDict, total=False):
    country: str
    label: str | None
    extra_headers: Headers | None
    extra_query: Query | None
    extra_body: Body | None
    timeout: float | httpx.Timeout | None | NotGiven
    idempotency_key: str | None


class MessageOptions(TypedDict, total=False):
    direction: Literal["all", "inbound", "outbound"]
    since: str | datetime
    extra_headers: Headers | None
    extra_query: Query | None
    extra_body: Body | None
    timeout: float | httpx.Timeout | None | NotGiven


class Numbers(CloudResource):
    """Operate on the phone numbers of one cloud account."""

    async def create(
        self,
        *,
        plan: ResourcePlan | str | None = None,
        on_checkout: CheckoutCallback | None = None,
        checkout: CheckoutMode = "error",
        payment_timeout: float = 600,
        **params: Unpack[NumberCreateOptions],
    ) -> NumberCreateResponse:
        """Provision a number or expose checkout without buying a duplicate."""
        mode = self._billing.require(
            Billing.INCLUDED, "Create number", plan=plan, invalid_operation="create"
        )
        on_checkout = checkout_callback(checkout, on_checkout)
        self._billing.validate_create_params(params)
        unknown = params.keys() - NumberCreateOptions.__annotations__.keys()
        if unknown:
            raise TypeError(f"Unexpected create options: {', '.join(sorted(unknown))}")
        purchase = cast(NumberCreateParams, params)
        purchase["billing_preference"] = self._billing.resource_preference(plan)
        async with self._client(mode) as sdk:
            try:
                with self._errors("Create number"):
                    response = await sdk.numbers.create(**purchase)
                    await self._wait_for_purchase(
                        sdk, response, on_checkout, payment_timeout
                    )
            except CloudConflict as exc:
                if exc.code == "included_number_capacity":
                    raise IncludedCapacityUnavailable(
                        "number", country=params.get("country")
                    ) from None
                if exc.code != "purchase_in_progress":
                    raise
                conflict = await self._pending_purchase(sdk, exc, purchase, mode)
                raise conflict from None
            return response

    async def _pending_purchase(
        self,
        sdk: AsyncMobilerun,
        conflict: CloudConflict,
        params: NumberCreateParams,
        mode: Billing,
    ) -> CloudConflict:
        # The listing cannot verify idempotency or opaque request overrides.
        pending: list[NumberItem] = []
        if (
            mode is Billing.PAID
            and params.get("billing_preference") != "included_only"
            and params.get("idempotency_key") is None
            and not any(
                params.get(key)
                for key in ("extra_body", "extra_query", "extra_headers")
            )
        ):
            try:
                with self._errors("List numbers"):
                    pending = [
                        item
                        for item in await self._list_pages(sdk)
                        if item.state in {"awaiting_payment", "provisioning"}
                    ]
            except CloudAPIError:
                # If lookup fails, keep the original purchase conflict.
                return CloudConflict(
                    operation="Create number",
                    status=409,
                    request_id=conflict.request_id,
                )

        if len(pending) == 1:
            item = pending[0]
            country = params.get("country")
            # Provisioning may represent an included slot, not a paid checkout.
            if (
                item.state == "awaiting_payment"
                and (
                    country is None
                    or (item.country_code or "").upper() == country.upper()
                )
                and params.get("label") == item.label
            ):
                checkout = (
                    Checkout(item.checkout_url, None, "phone number", item.id)
                    if item.checkout_url
                    else None
                )
                return PurchaseInProgress(item.id, checkout)
        failure = CloudConflict(
            operation="Create number", status=409, request_id=conflict.request_id
        )
        failure.add_note(
            "Another number purchase is pending. Check it in the dashboard; checkout was not resumed."
        )
        return failure

    async def _wait_for_purchase(
        self,
        sdk: AsyncMobilerun,
        response: NumberCreateResponse,
        on_checkout: CheckoutCallback | None,
        timeout: float,
    ) -> None:
        number_id = response.data.number_id

        async def fetch(client: AsyncMobilerun) -> PaymentSnapshot:
            data = (await client.numbers.retrieve(number_id)).data
            return PaymentSnapshot(data.state, data.checkout_url)

        async def resume(timeout: float) -> NumberRetrieveResponse:
            # The original create may have closed its client before the caller resumes.
            async with self._request("Retrieve number", Billing.NO_COMMERCE) as client:
                await PaymentFlow(
                    "phone number", number_id, lambda: fetch(client)
                ).wait_until_active(timeout=timeout)
                return await client.numbers.retrieve(number_id)

        await PaymentFlow(
            "phone number", number_id, lambda: fetch(sdk)
        ).wait_for_payment(
            PaymentSnapshot(response.data.state, response.data.checkout_url),
            resume=resume,
            on_checkout=on_checkout,
            timeout=timeout,
        )

    @staticmethod
    async def _list_pages(sdk: AsyncMobilerun) -> builtins.list[NumberItem]:
        items, page = [], 1
        while True:
            response = await sdk.numbers.list(page=page, page_size=100)
            items.extend(response.items)
            if not response.pagination.has_next:
                return items
            page += 1

    async def list(self) -> builtins.list[NumberItem]:
        """List every number page."""
        async with self._request("List numbers", Billing.NO_COMMERCE) as sdk:
            return await self._list_pages(sdk)

    async def retrieve(self, number_id: str) -> NumberRetrieveResponse:
        """Retrieve a number."""
        async with self._request("Retrieve number", Billing.NO_COMMERCE) as sdk:
            return await sdk.numbers.retrieve(number_id)

    async def delete(self, number_id: str) -> NumberDeleteResponse:
        """Release a number."""
        async with self._request("Release number", Billing.NO_COMMERCE) as sdk:
            return await sdk.numbers.delete(number_id)

    async def countries(self) -> NumberCountriesResponse:
        """List number countries."""
        async with self._request("List number countries", Billing.NO_COMMERCE) as sdk:
            return await sdk.numbers.countries()

    async def capacity(self, country: str) -> NumberCapacityResponse:
        """Retrieve number capacity."""
        async with self._request(
            "Retrieve number capacity", Billing.NO_COMMERCE
        ) as sdk:
            return await sdk.numbers.capacity(country=country)

    async def messages(
        self,
        number_id: str,
        *,
        after: str | datetime | None = None,
        **params: Unpack[MessageOptions],
    ) -> builtins.list[MessageItem]:
        """List every SMS message page."""
        if after is not None:
            params["since"] = (
                to_api_timestamp(after) if isinstance(after, datetime) else after
            )
        async with self._request("List SMS messages", Billing.NO_COMMERCE) as sdk:
            items, page = [], 1
            while True:
                response = await sdk.numbers.messages.list(
                    number_id, page=page, page_size=100, **params
                )
                items.extend(response.items)
                if not response.pagination.has_next:
                    return items
                page += 1

    async def send(self, number_id: str, to: str, text: str) -> MessageSendResponse:
        """Send an SMS using an existing number."""
        async with self._request("Send SMS", Billing.PAID) as sdk:
            return await sdk.numbers.messages.send(number_id, to=to, body=text)
