"""SDK operations for cloud mailboxes and their messages."""

from __future__ import annotations

import builtins
from functools import partial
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

from mobilerun.clients.cloud.billing.checkout import PaymentFlow
from mobilerun.clients.cloud.billing.policy import (
    resource_preference,
    validate_create_params,
)
from mobilerun.clients.cloud.resources.base import CloudResource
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
        mode = self._authorize("Mailboxes.create", billing, plan=plan)
        on_checkout = checkout_callback(checkout, on_checkout)
        validate_create_params(params)
        unknown = params.keys() - MailboxCreateParams.__annotations__.keys()
        if unknown:
            raise TypeError(f"Unexpected create options: {', '.join(sorted(unknown))}")
        params["billing_preference"] = resource_preference(mode, plan)
        try:
            async with self._request("Mailboxes.create", mode) as sdk:
                response = await sdk.mailboxes.create(**params)
                data = response.data
                if data.status not in AWAITING_PAYMENT_STATUSES:
                    return response
                mailbox_id = data.id
                await PaymentFlow(
                    "mailbox",
                    mailbox_id,
                    partial(self._payment_snapshot, sdk, mailbox_id),
                ).wait_for_payment(
                    PaymentSnapshot(
                        data.status, data.checkout_url, data.checkout_expires_at
                    ),
                    resume=partial(self._resume_checkout, mailbox_id),
                    on_checkout=on_checkout,
                    timeout=payment_timeout,
                )
                return response
        except CloudConflict as exc:
            if exc.code == "included_mailbox_capacity":
                raise IncludedCapacityUnavailable("mailbox") from None
            raise

    @staticmethod
    async def _payment_snapshot(
        sdk: AsyncMobilerun, mailbox_id: str
    ) -> PaymentSnapshot:
        data = (await sdk.mailboxes.retrieve(mailbox_id)).data
        return PaymentSnapshot(data.status, data.checkout_url, data.checkout_expires_at)

    async def _resume_checkout(
        self, mailbox_id: str, timeout: float
    ) -> MailboxRetrieveResponse:
        mode = self._authorize("Mailboxes.resume_checkout", Billing.NO_COMMERCE)
        async with self._request("Mailboxes.resume_checkout", mode) as sdk:
            await PaymentFlow(
                "mailbox",
                mailbox_id,
                partial(self._payment_snapshot, sdk, mailbox_id),
            ).wait_until_active(timeout=timeout)
            return await sdk.mailboxes.retrieve(mailbox_id)

    async def list(
        self, *, billing: Billing | str | None = None
    ) -> builtins.list[Item]:
        """List every mailbox page."""
        mode = self._authorize("Mailboxes.list", billing)
        async with self._request("Mailboxes.list", mode) as sdk:
            items, page = [], 1
            while True:
                response = await sdk.mailboxes.list(page=page, page_size=100)
                items.extend(response.items)
                if not response.pagination.has_next:
                    return items
                page += 1

    async def retrieve(
        self, mailbox_id: str, *, billing: Billing | str | None = None
    ) -> MailboxRetrieveResponse:
        """Retrieve a mailbox."""
        mode = self._authorize("Mailboxes.retrieve", billing)
        async with self._request("Mailboxes.retrieve", mode) as sdk:
            return await sdk.mailboxes.retrieve(mailbox_id)

    async def delete(
        self, mailbox_id: str, *, billing: Billing | str | None = None
    ) -> MailboxDeleteResponse:
        """Release a mailbox."""
        mode = self._authorize("Mailboxes.delete", billing)
        async with self._request("Mailboxes.delete", mode) as sdk:
            return await sdk.mailboxes.delete(mailbox_id)

    async def capacity(
        self, *, billing: Billing | str | None = None
    ) -> MailboxCapacityResponse:
        """Retrieve mailbox capacity."""
        mode = self._authorize("Mailboxes.capacity", billing)
        async with self._request("Mailboxes.capacity", mode) as sdk:
            return await sdk.mailboxes.capacity()

    async def otp(
        self,
        mailbox_id: str,
        *,
        billing: Billing | str | None = None,
        **params: Unpack[MailboxOtpParams],
    ) -> MailboxOtpResponse | None:
        """Retrieve an OTP; no matching message returns None."""
        mode = self._authorize("Mailboxes.otp", billing)
        try:
            async with self._request("Mailboxes.otp", mode) as sdk:
                return await sdk.mailboxes.otp(mailbox_id, **params)
        except CloudResourceNotFound:
            return None

    async def messages(
        self, mailbox_id: str, *, billing: Billing | str | None = None
    ) -> builtins.list[MessageItem]:
        """List all mailbox message pages."""
        mode = self._authorize("Mailboxes.messages", billing)
        async with self._request("Mailboxes.messages", mode) as sdk:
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
