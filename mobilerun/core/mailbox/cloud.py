"""A resource-bound cloud mailbox extension."""

import asyncio
from collections.abc import AsyncIterator, Callable, Generator
from datetime import datetime, timezone
from types import TracebackType
from typing import Any, Self, TypedDict

from mobilerun.clients.cloud.resources.mailboxes import Mailboxes, MessageItem
from mobilerun.clients.cloud.transport.client import AsyncMobilerun
from mobilerun.core.extensions import function
from mobilerun.core.mailbox.base import Mailbox
from mobilerun.errors import ExtensionClosed
from mobilerun.errors.cloud import CloudAPIError, PaymentRequired
from mobilerun.models.checkout import AWAITING_PAYMENT_STATUSES, CheckoutCallback
from mobilerun.models.context import ContextItem
from mobilerun.models.mailbox import MailboxProduct
from mobilerun.utils.checkout.presentation import CheckoutMode, checkout_callback
from mobilerun.utils.cloud.errors import account_call, resource_recovery
from mobilerun.utils.cloud.products import mailbox_product
from mobilerun.utils.codes import wait_for_code
from mobilerun.utils.timestamps import to_api_timestamp


class _CreateParams(TypedDict, total=False):
    label: str


class CloudMailbox(Mailbox):
    """Read messages from one existing mailbox; closing never deletes it."""

    is_cloud = True

    def __init__(
        self,
        mailbox_id: str,
        *,
        client: AsyncMobilerun | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        if not isinstance(mailbox_id, str) or not mailbox_id.strip():
            raise ValueError("Resource id must not be empty")
        self._id = mailbox_id
        self._mailboxes = Mailboxes(client=client)
        self._address: str | None = None
        self._lock = asyncio.Lock()
        self._resource_closed = False

    @classmethod
    def _from_ready(
        cls,
        mailbox_id: str,
        address: str,
        *,
        client: AsyncMobilerun | None,
        name: str | None,
    ) -> Self:
        mailbox = cls(mailbox_id, client=client, name=name)
        mailbox._address = address
        return mailbox

    @property
    def id(self) -> str:
        return self._id

    @property
    def address(self) -> str | None:
        return self._address

    def __await__(self) -> Generator[Any, None, Self]:
        return self._ready().__await__()

    async def _ready(self) -> Self:
        async with self._lock:
            self._ensure_open()
            if self._address is None:
                self._address = (await self._mailboxes.retrieve(self.id)).data.address
        return self

    async def __aenter__(self) -> Self:
        return await self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    async def context(self) -> tuple[ContextItem, ...]:
        return (ContextItem(self.name, "mailbox", {"address": self.address}),)

    @function
    async def messages(self) -> list[MessageItem]:
        """List email message history for this mailbox."""
        async with self._lock:
            self._ensure_open()
            return await self._mailboxes.messages(self.id)

    @function
    async def wait_for_code(
        self,
        *,
        sender: str | None = None,
        timeout: float = 60,
        after: datetime | None = None,
    ) -> str:
        """Wait for a verification code sent to this mailbox."""
        since = to_api_timestamp(after or datetime.now(timezone.utc))

        async def fetch(sender: str | None) -> str | None:
            response = await self._mailboxes.otp(
                self.id,
                after=since,
                min_length=4,
                max_length=8,
                **({"sender": sender} if sender is not None else {}),
            )
            return response.data.code if response and response.data else None

        async with self._lock:
            self._ensure_open()
            return await wait_for_code(fetch, timeout=timeout, sender=sender)

    def _ensure_open(self) -> None:
        if self._resource_closed:
            raise ExtensionClosed("Mailbox is closed")

    async def on_close(self) -> None:
        async with self._lock:
            self._resource_closed = True

    @classmethod
    async def list(
        cls, *, client: AsyncMobilerun | None = None
    ) -> AsyncIterator[MailboxProduct]:
        """Yield all account mailboxes."""
        mailboxes = Mailboxes(client=client)
        page = 1
        while True:
            result = await account_call(mailboxes.list_page(page))
            for row in result.items:
                yield mailbox_product(row)
            if not result.pagination.has_next:
                return
            page += 1

    @classmethod
    async def get(
        cls, mailbox_id: str, *, client: AsyncMobilerun | None = None
    ) -> MailboxProduct:
        return mailbox_product(
            (await account_call(Mailboxes(client=client).retrieve(mailbox_id))).data
        )

    @classmethod
    async def included_available(
        cls, *, client: AsyncMobilerun | None = None
    ) -> int | None:
        """Return a capacity snapshot; None means unlimited."""
        data = (await account_call(Mailboxes(client=client).capacity())).data
        return 0 if data.status == "not_included" else data.remaining

    @classmethod
    async def create(
        cls,
        *,
        client: AsyncMobilerun | None = None,
        billing_preference: str | None = None,
        label: str | None = None,
        name: str | None = None,
        checkout: CheckoutMode = "error",
        payment_timeout: float = 600,
        on_checkout: CheckoutCallback | None = None,
        _on_created: Callable[[str], None] | None = None,
    ) -> Self:
        """Create a persistent mailbox; checkout and readiness share a post-create timeout."""
        params: _CreateParams = {}
        if label is not None:
            params["label"] = label
        mailboxes = Mailboxes(client=client)
        callback = checkout_callback(checkout, on_checkout)

        async def ready(mailbox_id: str) -> Self:
            while True:
                data = (await account_call(mailboxes.retrieve(mailbox_id))).data
                if data.status == "active" and data.address:
                    return cls._from_ready(
                        mailbox_id, data.address, client=client, name=name
                    )
                if data.status not in {
                    *AWAITING_PAYMENT_STATUSES,
                    "active",
                    "provisioning",
                }:
                    raise CloudAPIError(code="payment_failed", status=data.status)
                await asyncio.sleep(1)

        created_id: str | None = None

        loop = asyncio.get_running_loop()
        deadline = asyncio.timeout(None)

        def remember(resource_id: str) -> None:
            nonlocal created_id
            created_id = resource_id
            deadline.reschedule(loop.time() + payment_timeout)
            if _on_created is not None:
                _on_created(resource_id)

        try:
            with resource_recovery("mailbox", lambda: created_id):
                async with deadline:
                    result = await account_call(
                        mailboxes.create(
                            billing_preference=billing_preference,
                            on_checkout=callback,
                            payment_timeout=payment_timeout,
                            _on_created=remember,
                            **params,
                        )
                    )
                    data = result.data
                    if created_id is None:
                        remember(data.id)
                    if data.status == "active" and data.address:
                        return cls._from_ready(
                            data.id, data.address, client=client, name=name
                        )
                    return await ready(data.id)
        except PaymentRequired as error:
            pending_checkout = error.checkout

        async def resume(timeout: float) -> Self:
            with resource_recovery("mailbox", lambda: pending_checkout.resource_id):
                async with asyncio.timeout(timeout):
                    return await ready(pending_checkout.resource_id)

        raise PaymentRequired(pending_checkout, resume) from None

    async def release(self) -> str:
        """Explicitly release this resource; closing alone never releases it."""
        return (await account_call(self._mailboxes.delete(self.id))).data.status
