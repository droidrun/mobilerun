"""SDK operations for cloud mailboxes and their messages."""

from __future__ import annotations

import builtins
from datetime import datetime
from functools import partial
from typing import Literal, Unpack, cast

from mobilerun_core import Mailboxes as CoreMailboxes
from mobilerun_core.domains.cloud import (
    CloudClient,
    MailboxCapacityResponse,
    MailboxCreateResponse,
    MailboxItem,
    MailboxOtpParams,
    MailboxOtpResponse,
    MailboxRetrieveResponse,
)
from mobilerun_core.domains.cloud import MailboxCreateParams as MailboxCreateParams
from mobilerun_core.domains.cloud import MailboxDeleteResponse as MailboxDeleteResponse
from mobilerun_core.domains.cloud import MailboxMessageItem as MessageItem

from mobilerun.clients.cloud.billing.checkout import PaymentFlow
from mobilerun.clients.cloud.resources.base import CloudResource
from mobilerun.clients.cloud.transport.request_options import RequestOptions
from mobilerun.errors import (
    CloudConflict,
    CloudResourceNotFound,
    IncludedCapacityUnavailable,
)
from mobilerun.errors.base import InvalidParameter
from mobilerun.models.checkout import (
    AWAITING_PAYMENT_STATUSES,
    CheckoutCallback,
    PaymentSnapshot,
)
from mobilerun.utils.checkout.presentation import CheckoutMode, checkout_callback
from mobilerun.utils.validation import (
    validate_id,
    validate_timeout,
)


class Mailboxes(CloudResource):
    """Operate on the mailboxes of one cloud account."""

    async def create(
        self,
        *,
        billing_preference: str | None = None,
        on_checkout: CheckoutCallback | None = None,
        checkout: CheckoutMode = "error",
        payment_timeout: float = 600,
        **params: Unpack[MailboxCreateParams],
    ) -> MailboxCreateResponse:
        """Provision a mailbox or hand off checkout for the new mailbox."""
        validate_timeout(payment_timeout)
        on_checkout = checkout_callback(checkout, on_checkout)
        if billing_preference is not None and not isinstance(billing_preference, str):
            raise InvalidParameter("billing_preference", "use a string")
        for key in ("domain_id", "label", "local_part"):
            if key in params and not isinstance(params[key], str):
                raise InvalidParameter(key, "use a string")
        unknown = params.keys() - (
            MailboxCreateParams.__annotations__.keys()
            | RequestOptions.__annotations__.keys()
        )
        if unknown:
            raise InvalidParameter("create options", "use supported mailbox options")
        if billing_preference is not None:
            params["billing_preference"] = cast(
                Literal["included", "included_only", "rent"], billing_preference
            )
        try:
            async with self._request("Mailboxes.create") as sdk:
                response = await sdk.mailboxes.create(**params)
                data = response.data
                if data.status not in AWAITING_PAYMENT_STATUSES:
                    return response
                mailbox_id = data.id
                await self._payment_flow(sdk, mailbox_id).wait_for_payment(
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
    def _payment_flow(sdk: CloudClient, mailbox_id: str) -> PaymentFlow:
        mailbox = CoreMailboxes(client=sdk).from_id(mailbox_id)

        async def fetch() -> PaymentSnapshot:
            data = (await mailbox.refresh()).data
            return PaymentSnapshot(
                data.status, data.checkout_url, data.checkout_expires_at
            )

        return PaymentFlow("mailbox", mailbox_id, fetch)

    async def _resume_checkout(
        self, mailbox_id: str, timeout: float
    ) -> MailboxRetrieveResponse:
        async with self._request("Mailboxes.resume_checkout") as sdk:
            mailbox = CoreMailboxes(client=sdk).from_id(mailbox_id)
            response: MailboxRetrieveResponse | None = None

            async def fetch() -> PaymentSnapshot:
                nonlocal response
                response = await mailbox.refresh()
                data = response.data
                # Activation can precede assignment of the address.
                if data.status == "active" and not data.address:
                    return PaymentSnapshot("provisioning")
                return PaymentSnapshot(data.status)

            await PaymentFlow("mailbox", mailbox_id, fetch).wait_until_active(
                timeout=timeout
            )
            assert response is not None
            return response

    async def list(self) -> builtins.list[MailboxItem]:
        """List every mailbox page."""
        async with self._request("Mailboxes.list") as sdk:
            return [
                cast(MailboxItem, box.info)
                async for box in CoreMailboxes(client=sdk).list(page=1, page_size=100)
            ]

    async def retrieve(self, mailbox_id: str) -> MailboxRetrieveResponse:
        """Retrieve a mailbox."""
        validate_id(mailbox_id, "mailbox_id")
        async with self._request("Mailboxes.retrieve") as sdk:
            return await CoreMailboxes(client=sdk).from_id(mailbox_id).refresh()

    async def delete(self, mailbox_id: str) -> MailboxDeleteResponse:
        """Release a mailbox."""
        validate_id(mailbox_id, "mailbox_id")
        async with self._request("Mailboxes.delete") as sdk:
            return await CoreMailboxes(client=sdk).from_id(mailbox_id).delete()

    async def capacity(self) -> MailboxCapacityResponse:
        """Retrieve mailbox capacity."""
        async with self._request("Mailboxes.capacity") as sdk:
            return await CoreMailboxes(client=sdk).capacity()

    async def otp(
        self,
        mailbox_id: str,
        **params: Unpack[MailboxOtpParams],
    ) -> MailboxOtpResponse | None:
        """Retrieve an OTP; no matching message returns None."""
        validate_id(mailbox_id, "mailbox_id")
        if params.keys() - MailboxOtpParams.__annotations__.keys():
            raise InvalidParameter("OTP options", "use supported mailbox OTP options")
        for key in ("min_length", "max_length"):
            if key in params:
                if type(params[key]) is not int:
                    raise InvalidParameter(key, "use an integer")
        if "sender" in params and not isinstance(params["sender"], str):
            raise InvalidParameter("sender", "use a string")
        if "after" in params and not isinstance(params["after"], (str, datetime)):
            raise InvalidParameter("after", "use a timestamp")
        try:
            async with self._request("Mailboxes.otp") as sdk:
                return await CoreMailboxes(client=sdk).from_id(mailbox_id).otp(**params)
        except CloudResourceNotFound:
            return None

    async def wait_for_otp(
        self, mailbox_id: str, sender: str | None, timeout: float
    ) -> str:
        """Wait for a new email code using the SDK mailbox."""
        from mobilerun.utils.codes import wait_for_otp

        validate_id(mailbox_id, "mailbox_id")
        async with self._request("Mailboxes.wait_for_otp") as sdk:
            mailbox = await CoreMailboxes(client=sdk).get(mailbox_id)
            return await wait_for_otp(mailbox, sender=sender, timeout=timeout)

    async def messages(self, mailbox_id: str) -> builtins.list[MessageItem]:
        """List all mailbox message pages."""
        validate_id(mailbox_id, "mailbox_id")
        async with self._request("Mailboxes.messages") as sdk:
            mailbox = CoreMailboxes(client=sdk).from_id(mailbox_id)
            return [
                cast(MessageItem, item.info) async for item in mailbox.messages.list()
            ]
