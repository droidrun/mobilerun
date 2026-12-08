"""SDK operations for cloud phone numbers and their messages."""

from __future__ import annotations

import builtins
from datetime import datetime
from functools import partial
from typing import Literal, Unpack, cast

from mobilerun_sdk import AsyncMobilerun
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

from mobilerun.clients.cloud.billing import operations
from mobilerun.clients.cloud.billing.checkout import PaymentFlow
from mobilerun.clients.cloud.billing.policy import (
    resource_preference,
    validate_create_params,
)
from mobilerun.clients.cloud.resources.base import CloudResource
from mobilerun.clients.cloud.transport.request_options import RequestOptions
from mobilerun.errors import (
    CloudAPIError,
    CloudConflict,
    IncludedCapacityUnavailable,
    PurchaseInProgress,
)
from mobilerun.models.billing import Billing, ResourcePlan
from mobilerun.models.checkout import (
    AWAITING_PAYMENT,
    Checkout,
    CheckoutCallback,
    PaymentSnapshot,
)
from mobilerun.utils.checkout.presentation import CheckoutMode, checkout_callback
from mobilerun.utils.timestamps import to_api_timestamp


class NumberCreateOptions(RequestOptions, total=False):
    country: str
    label: str | None
    idempotency_key: str | None


class MessageOptions(RequestOptions, total=False):
    direction: Literal["all", "inbound", "outbound"]
    since: str | datetime


class Numbers(CloudResource):
    """Operate on the phone numbers of one cloud account."""

    async def create(
        self,
        *,
        billing: Billing | str | None = None,
        plan: ResourcePlan | str | None = None,
        on_checkout: CheckoutCallback | None = None,
        checkout: CheckoutMode = "error",
        payment_timeout: float = 600,
        **params: Unpack[NumberCreateOptions],
    ) -> NumberCreateResponse:
        """Provision a number or expose checkout without buying a duplicate."""
        mode = self._authorize("Numbers.create", billing, plan=plan)
        on_checkout = checkout_callback(checkout, on_checkout)
        validate_create_params(params)
        unknown = params.keys() - NumberCreateOptions.__annotations__.keys()
        if unknown:
            raise TypeError(f"Unexpected create options: {', '.join(sorted(unknown))}")
        purchase = cast(NumberCreateParams, params)
        purchase["billing_preference"] = resource_preference(mode, plan)
        async with self._request("Numbers.create", mode) as sdk:
            try:
                with self._errors("Numbers.create"):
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
                with self._errors("Numbers.list"):
                    pending = [
                        item
                        for item in await self._list_pages(sdk)
                        if item.state in {AWAITING_PAYMENT, "provisioning"}
                    ]
            except CloudAPIError:
                # If lookup fails, keep the original purchase conflict.
                return CloudConflict(
                    operation=operations.OPERATIONS["Numbers.create"].label,
                    status=409,
                    request_id=conflict.request_id,
                )

        if len(pending) == 1:
            item = pending[0]
            country = params.get("country")
            # Provisioning may represent an included slot, not a paid checkout.
            if (
                item.state == AWAITING_PAYMENT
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
            operation=operations.OPERATIONS["Numbers.create"].label,
            status=409,
            request_id=conflict.request_id,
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

        await PaymentFlow(
            "phone number", number_id, partial(self._payment_snapshot, sdk, number_id)
        ).wait_for_payment(
            PaymentSnapshot(response.data.state, response.data.checkout_url),
            resume=partial(self._resume_checkout, number_id),
            on_checkout=on_checkout,
            timeout=timeout,
        )

    @staticmethod
    async def _payment_snapshot(sdk: AsyncMobilerun, number_id: str) -> PaymentSnapshot:
        data = (await sdk.numbers.retrieve(number_id)).data
        return PaymentSnapshot(data.state, data.checkout_url)

    async def _resume_checkout(
        self, number_id: str, timeout: float
    ) -> NumberRetrieveResponse:
        mode = self._authorize("Numbers.resume_checkout", Billing.NO_COMMERCE)
        async with self._request("Numbers.resume_checkout", mode) as sdk:
            await PaymentFlow(
                "phone number",
                number_id,
                partial(self._payment_snapshot, sdk, number_id),
            ).wait_until_active(timeout=timeout)
            return await sdk.numbers.retrieve(number_id)

    @staticmethod
    async def _list_pages(sdk: AsyncMobilerun) -> builtins.list[NumberItem]:
        items, page = [], 1
        while True:
            response = await sdk.numbers.list(page=page, page_size=100)
            items.extend(response.items)
            if not response.pagination.has_next:
                return items
            page += 1

    async def list(
        self, *, billing: Billing | str | None = None
    ) -> builtins.list[NumberItem]:
        """List every number page."""
        mode = self._authorize("Numbers.list", billing)
        async with self._request("Numbers.list", mode) as sdk:
            return await self._list_pages(sdk)

    async def retrieve(
        self, number_id: str, *, billing: Billing | str | None = None
    ) -> NumberRetrieveResponse:
        """Retrieve a number."""
        mode = self._authorize("Numbers.retrieve", billing)
        async with self._request("Numbers.retrieve", mode) as sdk:
            return await sdk.numbers.retrieve(number_id)

    async def delete(
        self, number_id: str, *, billing: Billing | str | None = None
    ) -> NumberDeleteResponse:
        """Release a number."""
        mode = self._authorize("Numbers.delete", billing)
        async with self._request("Numbers.delete", mode) as sdk:
            return await sdk.numbers.delete(number_id)

    async def countries(
        self, *, billing: Billing | str | None = None
    ) -> NumberCountriesResponse:
        """List number countries."""
        mode = self._authorize("Numbers.countries", billing)
        async with self._request("Numbers.countries", mode) as sdk:
            return await sdk.numbers.countries()

    async def capacity(
        self, country: str, *, billing: Billing | str | None = None
    ) -> NumberCapacityResponse:
        """Retrieve number capacity."""
        mode = self._authorize("Numbers.capacity", billing)
        async with self._request("Numbers.capacity", mode) as sdk:
            return await sdk.numbers.capacity(country=country)

    async def messages(
        self,
        number_id: str,
        *,
        billing: Billing | str | None = None,
        after: str | datetime | None = None,
        **params: Unpack[MessageOptions],
    ) -> builtins.list[MessageItem]:
        """List every SMS message page."""
        mode = self._authorize("Numbers.messages", billing)
        if after is not None:
            params["since"] = (
                to_api_timestamp(after) if isinstance(after, datetime) else after
            )
        async with self._request("Numbers.messages", mode) as sdk:
            items, page = [], 1
            while True:
                response = await sdk.numbers.messages.list(
                    number_id, page=page, page_size=100, **params
                )
                items.extend(response.items)
                if not response.pagination.has_next:
                    return items
                page += 1

    async def send(
        self,
        number_id: str,
        to: str,
        text: str,
        *,
        billing: Billing | str | None = None,
    ) -> MessageSendResponse:
        """Send an SMS using an existing number."""
        mode = self._authorize("Numbers.send", billing)
        async with self._request("Numbers.send", mode) as sdk:
            return await sdk.numbers.messages.send(number_id, to=to, body=text)
