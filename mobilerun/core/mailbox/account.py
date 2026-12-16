"""Explicit mailbox account operations; creation may incur charges."""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Protocol, TypedDict

from mobilerun.clients.cloud.resources.mailboxes import Mailboxes
from mobilerun.clients.cloud.transport.client import AsyncMobilerun
from mobilerun.clients.cloud.transport.errors import account_call
from mobilerun.core.mailbox.cloud import CloudMailbox
from mobilerun.errors.cloud import CloudAPIError, PaymentRequired
from mobilerun.models.checkout import AWAITING_PAYMENT_STATUSES, CheckoutCallback
from mobilerun.models.mailbox import MailboxProduct
from mobilerun.utils.checkout.presentation import CheckoutMode, checkout_callback


class _CreateParams(TypedDict, total=False):
    label: str


class _Row(Protocol):
    @property
    def id(self) -> str: ...
    @property
    def address(self) -> str | None: ...
    @property
    def status(self) -> str: ...


def _product(row: _Row) -> MailboxProduct:
    return MailboxProduct(row.id, row.address, row.status)


async def list_mailboxes(
    *, client: AsyncMobilerun | None = None
) -> AsyncIterator[MailboxProduct]:
    """Yield all account mailboxes."""
    mailboxes = Mailboxes(client=client)
    page = 1
    while True:
        result = await account_call(mailboxes.list_page(page))
        for row in result.items:
            yield _product(row)
        if not result.pagination.has_next:
            return
        page += 1


async def get_mailbox(
    mailbox_id: str, *, client: AsyncMobilerun | None = None
) -> MailboxProduct:
    return _product(
        (await account_call(Mailboxes(client=client).retrieve(mailbox_id))).data
    )


async def create_mailbox(
    *,
    client: AsyncMobilerun | None = None,
    billing_preference: str | None = None,
    label: str | None = None,
    name: str | None = None,
    checkout: CheckoutMode = "error",
    payment_timeout: float = 600,
    on_checkout: CheckoutCallback | None = None,
    _on_created: Callable[[str], None] | None = None,
) -> CloudMailbox:
    """Create a persistent mailbox; checkout and readiness share a post-create timeout."""
    params: _CreateParams = {}
    if label is not None:
        params["label"] = label
    mailboxes = Mailboxes(client=client)
    callback = checkout_callback(checkout, on_checkout)

    async def ready(mailbox_id: str) -> CloudMailbox:
        while True:
            data = (await account_call(mailboxes.retrieve(mailbox_id))).data
            if data.status == "active" and data.address:
                return CloudMailbox._from_ready(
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

    @asynccontextmanager
    async def recovery(mailbox_id: str | None = None) -> AsyncIterator[None]:
        try:
            yield
        except PaymentRequired:
            raise
        except BaseException as error:
            resource_id = mailbox_id or created_id
            if resource_id:
                if isinstance(error, CloudAPIError):
                    error.resource_id = resource_id
                elif isinstance(error, TimeoutError) and resource_id not in str(error):
                    raise TimeoutError(
                        f"Timed out waiting for mailbox {resource_id}; check or release it in the dashboard."
                    ) from None
                note = f"Mailbox {resource_id} was created; check or release it in the dashboard."
                error.add_note(note)
            raise

    loop = asyncio.get_running_loop()
    deadline = asyncio.timeout(None)

    def remember(resource_id: str) -> None:
        nonlocal created_id
        created_id = resource_id
        deadline.reschedule(loop.time() + payment_timeout)
        if _on_created is not None:
            _on_created(resource_id)

    try:
        async with recovery(), deadline:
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
                return CloudMailbox._from_ready(
                    data.id, data.address, client=client, name=name
                )
            return await ready(data.id)
    except PaymentRequired as error:
        pending_checkout = error.checkout

    async def resume(timeout: float) -> CloudMailbox:
        async with recovery(pending_checkout.resource_id), asyncio.timeout(timeout):
            return await ready(pending_checkout.resource_id)

    raise PaymentRequired(pending_checkout, resume) from None


async def delete_mailbox(
    mailbox_id: str, *, client: AsyncMobilerun | None = None
) -> str:
    """Explicitly release a mailbox and return its resulting status."""
    return (await account_call(Mailboxes(client=client).delete(mailbox_id))).data.status


async def included_available(*, client: AsyncMobilerun | None = None) -> int | None:
    """Return a capacity snapshot; None means unlimited."""
    data = (await account_call(Mailboxes(client=client).capacity())).data
    return 0 if data.status == "not_included" else data.remaining
