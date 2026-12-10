"""SDK operations for cloud phone numbers and their messages."""

from __future__ import annotations

import builtins
from collections.abc import Callable
from datetime import datetime
from functools import partial
from typing import Literal, Unpack, cast, get_args, get_type_hints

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

from mobilerun.clients.cloud.billing.checkout import PaymentFlow
from mobilerun.clients.cloud.resources.base import CloudResource
from mobilerun.clients.cloud.transport.request_options import RequestOptions
from mobilerun.errors import (
    CloudAPIError,
    CloudConflict,
    IncludedCapacityUnavailable,
    PurchaseInProgress,
)
from mobilerun.errors.base import InvalidParameter
from mobilerun.models.checkout import (
    AWAITING_PAYMENT,
    Checkout,
    CheckoutCallback,
    PaymentSnapshot,
)
from mobilerun.utils.checkout.presentation import CheckoutMode, checkout_callback
from mobilerun.utils.network.quiet import quiet_transport_logs
from mobilerun.utils.timestamps import to_api_timestamp
from mobilerun.utils.validation import (
    validate_id,
    validate_timeout,
)

BILLING_PREFERENCES = get_args(
    get_args(
        get_type_hints(NumberCreateParams, include_extras=True)["billing_preference"]
    )[0]
)


class NumberCreateOptions(RequestOptions, total=False):
    country: str
    label: str | None
    idempotency_key: str | None


MessageDirection = Literal["all", "inbound", "outbound"]


class MessageOptions(RequestOptions, total=False):
    direction: MessageDirection
    since: str | datetime


class Numbers(CloudResource):
    """Operate on the phone numbers of one cloud account."""

    async def create(
        self,
        *,
        billing_preference: str | None = None,
        on_checkout: CheckoutCallback | None = None,
        checkout: CheckoutMode = "error",
        payment_timeout: float = 600,
        _on_created: Callable[[str], None] | None = None,
        **params: Unpack[NumberCreateOptions],
    ) -> NumberCreateResponse:
        """Provision a number or expose checkout without buying a duplicate."""
        validate_timeout(payment_timeout)
        on_checkout = checkout_callback(checkout, on_checkout)
        if billing_preference is not None and not isinstance(billing_preference, str):
            raise InvalidParameter("billing_preference", "use a string")
        if "country" in params:
            self._validate_country(params["country"])
        for key in ("label", "idempotency_key"):
            if (
                key in params
                and params[key] is not None
                and not isinstance(params[key], str)
            ):
                raise InvalidParameter(key, "use a string or None")
        unknown = params.keys() - NumberCreateOptions.__annotations__.keys()
        if unknown:
            raise InvalidParameter("create options", "use supported number options")
        purchase = cast(NumberCreateParams, params)
        if billing_preference is not None:
            purchase["billing_preference"] = cast(
                Literal["included", "included_only", "rent"], billing_preference
            )
        async with self._request("Numbers.create") as sdk:
            try:
                with self._errors("Numbers.create"):
                    response = await sdk.numbers.create(**purchase)
                    if _on_created is not None:
                        _on_created(response.data.number_id)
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
                conflict = await self._pending_purchase(sdk, exc, purchase)
                raise conflict from None
            return response

    async def _pending_purchase(
        self,
        sdk: AsyncMobilerun,
        conflict: CloudConflict,
        params: NumberCreateParams,
    ) -> CloudConflict:
        # The listing cannot verify idempotency or opaque request overrides.
        pending: list[NumberItem] = []
        if (
            params.get("billing_preference") != "included_only"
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
                    operation="Create number",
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
            operation="Create number",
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
        async with self._request("Numbers.resume_checkout") as sdk:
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

    async def list(self) -> builtins.list[NumberItem]:
        """List every number page."""
        async with self._request("Numbers.list") as sdk:
            return await self._list_pages(sdk)

    async def retrieve(self, number_id: str) -> NumberRetrieveResponse:
        """Retrieve a number."""
        validate_id(number_id, "number_id")
        async with self._request("Numbers.retrieve") as sdk:
            return await sdk.numbers.retrieve(number_id)

    async def delete(self, number_id: str) -> NumberDeleteResponse:
        """Release a number."""
        validate_id(number_id, "number_id")
        async with self._request("Numbers.delete") as sdk:
            return await sdk.numbers.delete(number_id)

    async def countries(self) -> NumberCountriesResponse:
        """List number countries."""
        async with self._request("Numbers.countries") as sdk:
            return await sdk.numbers.countries()

    async def capacity(self, country: str) -> NumberCapacityResponse:
        """Retrieve number capacity."""
        self._validate_country(country)
        async with self._request("Numbers.capacity") as sdk:
            return await sdk.numbers.capacity(country=country)

    async def messages(
        self,
        number_id: str,
        *,
        after: str | datetime | None = None,
        **params: Unpack[MessageOptions],
    ) -> builtins.list[MessageItem]:
        """List every SMS message page."""
        validate_id(number_id, "number_id")
        if params.keys() - MessageOptions.__annotations__.keys():
            raise InvalidParameter("message options", "use supported message options")
        if "direction" in params and not isinstance(params["direction"], str):
            raise InvalidParameter("direction", "use a string")
        if after is not None and not isinstance(after, (str, datetime)):
            raise InvalidParameter("after", "use a timestamp")
        if "since" in params and not isinstance(params["since"], (str, datetime)):
            raise InvalidParameter("since", "use a timestamp")
        if after is not None:
            params["since"] = (
                to_api_timestamp(after) if isinstance(after, datetime) else after
            )
        elif isinstance(params.get("since"), datetime):
            params["since"] = to_api_timestamp(params["since"])
        async with self._request("Numbers.messages") as sdk:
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
    ) -> MessageSendResponse:
        """Send an SMS using an existing number."""
        validate_id(number_id, "number_id")
        if not isinstance(to, str):
            raise InvalidParameter("to", "use a string")
        if not isinstance(text, str):
            raise InvalidParameter("text", "use a string")
        with quiet_transport_logs("mobilerun_sdk._base_client"):
            async with self._request("Numbers.send") as sdk:
                return await sdk.numbers.messages.send(number_id, to=to, body=text)

    @staticmethod
    def _validate_country(value: object) -> None:
        if not isinstance(value, str):
            raise InvalidParameter("country", "use a string")
