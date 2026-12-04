"""SDK operations for cloud mailboxes and their messages."""

from __future__ import annotations

import builtins
from typing import Unpack

from mobilerun_sdk import AsyncMobilerun, omit
from mobilerun_sdk.types.mailbox_capacity_response import MailboxCapacityResponse
from mobilerun_sdk.types.mailbox_create_params import (
    MailboxCreateParams as MailboxCreateParams,
)
from mobilerun_sdk.types.mailbox_create_response import MailboxCreateResponse
from mobilerun_sdk.types.mailbox_delete_response import (
    MailboxDeleteResponse as MailboxDeleteResponse,
)
from mobilerun_sdk.types.mailbox_list_response import Item
from mobilerun_sdk.types.mailbox_otp_params import MailboxOtpParams
from mobilerun_sdk.types.mailbox_otp_response import MailboxOtpResponse
from mobilerun_sdk.types.mailbox_retrieve_response import MailboxRetrieveResponse
from mobilerun_sdk.types.mailboxes.message_list_response import Item as MessageItem

from mobilerun.clients.cloud.payments import PaymentFlow
from mobilerun.clients.cloud.resource import CloudResource
from mobilerun.errors import (
    CloudConflict,
    CloudResourceNotFound,
    IncludedCapacityUnavailable,
)
from mobilerun.models.billing import Billing, ResourcePlan
from mobilerun.models.checkout import (
    AWAITING_PAYMENT_STATUSES,
    CheckoutCallback,
    PaymentSnapshot,
)
from mobilerun.utils.checkout.presentation import CheckoutMode, checkout_callback


class Mailboxes(CloudResource):
    """Operate on the mailboxes of one cloud account."""

    async def create(
        self,
        *,
        billing: Billing | str | None = None,
        plan: ResourcePlan | str | None = None,
        on_checkout: CheckoutCallback | None = None,
        checkout: CheckoutMode = "error",
        payment_timeout: float = 600,
        **params: Unpack[MailboxCreateParams],
    ) -> MailboxCreateResponse:
        """Provision a mailbox or hand off checkout for the new mailbox."""
        policy = self._billing_policy(billing)
        mode = policy.require(
            Billing.INCLUDED, "Create mailbox", plan=plan, invalid_operation="create"
        )
        on_checkout = checkout_callback(checkout, on_checkout)
        policy.validate_create_params(params)
        unknown = params.keys() - MailboxCreateParams.__annotations__.keys()
        if unknown:
            raise TypeError(f"Unexpected create options: {', '.join(sorted(unknown))}")
        params["billing_preference"] = policy.resource_preference(plan)
        async with self._client(mode) as sdk:
            try:
                with self._errors("Create mailbox"):
                    response = await sdk.mailboxes.create(**params)
                    data = response.data
                    if data.status not in AWAITING_PAYMENT_STATUSES:
                        return response
                    mailbox_id = data.id

                    async def fetch(client: AsyncMobilerun) -> PaymentSnapshot:
                        state = (await client.mailboxes.retrieve(mailbox_id)).data
                        return PaymentSnapshot(
                            state.status, state.checkout_url, state.checkout_expires_at
                        )

                    async def resume(timeout: float) -> MailboxRetrieveResponse:
                        async with self._client(Billing.NO_COMMERCE) as client:
                            with self._errors("Retrieve mailbox"):
                                await PaymentFlow(
                                    "mailbox", mailbox_id, lambda: fetch(client)
                                ).wait_until_active(timeout=timeout)
                                return await client.mailboxes.retrieve(mailbox_id)

                    await PaymentFlow(
                        "mailbox", mailbox_id, lambda: fetch(sdk)
                    ).wait_for_payment(
                        PaymentSnapshot(
                            data.status, data.checkout_url, data.checkout_expires_at
                        ),
                        resume=resume,
                        on_checkout=on_checkout,
                        timeout=payment_timeout,
                    )
            except CloudConflict as exc:
                if exc.code == "included_mailbox_capacity":
                    raise IncludedCapacityUnavailable("mailbox") from None
                raise
            return response

    async def list(self) -> builtins.list[Item]:
        """List every mailbox page."""
        async with self._request("List mailboxes", Billing.NO_COMMERCE) as sdk:
            items, page = [], 1
            while True:
                response = await sdk.mailboxes.list(page=page, page_size=100)
                items.extend(response.items)
                if not response.pagination.has_next:
                    return items
                page += 1

    async def retrieve(self, mailbox_id: str) -> MailboxRetrieveResponse:
        """Retrieve a mailbox."""
        async with self._request("Retrieve mailbox", Billing.NO_COMMERCE) as sdk:
            return await sdk.mailboxes.retrieve(mailbox_id)

    async def delete(self, mailbox_id: str) -> MailboxDeleteResponse:
        """Release a mailbox."""
        async with self._request("Release mailbox", Billing.NO_COMMERCE) as sdk:
            return await sdk.mailboxes.delete(mailbox_id)

    async def capacity(self) -> MailboxCapacityResponse:
        """Retrieve mailbox capacity."""
        async with self._request(
            "Retrieve mailbox capacity", Billing.NO_COMMERCE
        ) as sdk:
            return await sdk.mailboxes.capacity()

    async def otp(
        self, mailbox_id: str, **params: Unpack[MailboxOtpParams]
    ) -> MailboxOtpResponse | None:
        """Retrieve an OTP; no matching message returns None."""
        try:
            async with self._request(
                "Retrieve mailbox OTP", Billing.NO_COMMERCE
            ) as sdk:
                return await sdk.mailboxes.otp(mailbox_id, **params)
        except CloudResourceNotFound:
            return None

    async def messages(self, mailbox_id: str) -> builtins.list[MessageItem]:
        """List all mailbox message pages."""
        async with self._request("List mailbox messages", Billing.NO_COMMERCE) as sdk:
            items: list[MessageItem] = []
            cursor = None
            while True:
                response = await sdk.mailboxes.messages.list(
                    mailbox_id, cursor=cursor or omit
                )
                items.extend(response.items)
                cursor = response.next_cursor
                if not cursor:
                    return items
