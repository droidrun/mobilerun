"""Shared, presentation-free checkout polling for cloud resources."""

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from functools import partial
from typing import TypeVar, cast

from mobilerun_core import AsyncMobilerun
from mobilerun_core.resources.mailbox import CloudMailbox
from mobilerun_core.resources.phone_number import CloudPhoneNumber
from mobilerun_core.resources.proxy import CloudConnectProxy
from mobilerun_sdk import APIError

from mobilerun.clients.cloud.billing.creation_outcome import report_unknown_creation
from mobilerun.clients.cloud.billing.payment_flow import PaymentFlow
from mobilerun.errors import (
    CloudError,
    PaymentOutcomeUnknown,
    PaymentRequired,
)
from mobilerun.models.checkout import (
    Checkout,
    CheckoutCallback,
    PaymentSnapshot,
)
from mobilerun.utils.checkout.presentation import (
    browser_checkout,
    checkout_json_mode,
    print_checkout,
)
from mobilerun.utils.checkout.preserve_purchase import preserve_purchase

R = TypeVar("R", bound=CloudMailbox | CloudPhoneNumber | CloudConnectProxy)


async def checkout(
    run: AsyncMobilerun,
    pending: R | Awaitable[R],
    *,
    on_checkout: CheckoutCallback | None = None,
    timeout: float = 600,
) -> R:
    """Complete checkout and readiness for an allocation made on the open run.

    Without a callback, raise ``PaymentRequired`` when payment is needed.
    Resume on the same run with ``await error.wait_until_paid()``.
    """
    with report_unknown_creation():
        handle = await pending if inspect.isawaitable(pending) else pending
    if checkout_json_mode.get() and on_checkout in (browser_checkout, print_checkout):
        on_checkout = None
    connect: Callable[
        [str], Awaitable[CloudMailbox | CloudPhoneNumber | CloudConnectProxy]
    ]
    preparing: frozenset[str] = frozenset()
    non_rental: frozenset[str] = frozenset()
    usable = frozenset({"active", "cancel_scheduled"})
    if isinstance(handle, CloudMailbox):
        resource, connect = "mailbox", run.mailboxes.connect
        failed = frozenset({"billing_error", "archived"})
        non_rental = frozenset(
            {
                "pending_connection",
                "connection_expired",
                "connection_removed",
            }
        )
        if handle.status in non_rental:
            return handle
    elif isinstance(handle, CloudPhoneNumber):
        resource, connect = "phone number", run.phone_numbers.connect
        failed = frozenset({"failed", "expired"})
    elif isinstance(handle, CloudConnectProxy):
        resource, connect = "Connect proxy", run.proxies.connect
        failed = frozenset({"error", "ended"})
        preparing = frozenset({"checking"})
        usable = frozenset({"active", "cancelling"})
    else:
        raise TypeError(
            "checkout requires a cloud mailbox, phone number, or Connect proxy"
        )

    resource_id = handle.id
    latest = handle

    def lifecycle_state(candidate: R) -> str:
        return (
            candidate.state
            if isinstance(candidate, CloudPhoneNumber)
            else candidate.status
        )

    def has_required_fields(candidate: R) -> bool:
        if isinstance(candidate, CloudMailbox):
            return candidate.status in non_rental or bool(candidate.address)
        if isinstance(candidate, CloudPhoneNumber):
            return bool(candidate.phone_number)
        return True  # A Connect proxy is ready when active; routing uses its ID.

    async def retrieve() -> PaymentSnapshot:
        nonlocal latest
        latest = cast(R, await connect(resource_id))
        return PaymentSnapshot(lifecycle_state(latest))

    async def retrieve_checkout() -> PaymentSnapshot:
        sdk = run.client
        if isinstance(handle, CloudMailbox):
            mailbox = (await sdk.mailboxes.retrieve(resource_id)).data
            return PaymentSnapshot(
                mailbox.status, mailbox.checkout_url, mailbox.checkout_expires_at
            )
        if isinstance(handle, CloudPhoneNumber):
            number = (await sdk.numbers.retrieve(resource_id)).data
            return PaymentSnapshot(number.state, number.checkout_url)
        proxy = await sdk.connect.proxies.checkout(resource_id)
        return PaymentSnapshot(proxy.status, proxy.payment_url)

    flow = PaymentFlow(
        resource,
        resource_id,
        retrieve,
        preparing=preparing,
        failed=failed,
        active=usable | non_rental,
        has_required_fields=lambda: has_required_fields(latest),
    )
    initial_state = lifecycle_state(handle)
    if initial_state in flow.active and has_required_fields(handle):
        return handle
    if initial_state in flow.failed:
        raise CloudError(code="payment_failed", resource_id=resource_id)

    async def resume(previous: Checkout | None, timeout: float) -> R:
        try:
            with preserve_purchase(resource, resource_id):
                async with asyncio.timeout(timeout):
                    state = await retrieve()
                    if state.status in flow.active and has_required_fields(latest):
                        return latest
                    await flow.wait_for_payment(
                        state,
                        resume=resume,
                        previous_url=previous.url if previous is not None else None,
                        timeout=timeout,
                        retrieve_checkout=retrieve_checkout,
                    )
                    if lifecycle_state(
                        latest
                    ) not in flow.active or not has_required_fields(latest):
                        await flow.wait_until_active(timeout=timeout)
            return latest
        except PaymentRequired:
            raise
        except APIError:
            raise
        except CloudError as exc:
            if exc.code == "payment_failed":
                raise
            raise PaymentOutcomeUnknown(resource, resource_id, resume_unknown) from None
        except TimeoutError:
            raise
        except Exception:
            raise PaymentOutcomeUnknown(resource, resource_id, resume_unknown) from None

    resume_unknown = partial(resume, None)
    try:
        with preserve_purchase(resource, resource_id):
            async with asyncio.timeout(timeout):
                await flow.wait_for_payment(
                    PaymentSnapshot(initial_state),
                    resume=resume,
                    on_checkout=on_checkout,
                    timeout=timeout,
                    retrieve_checkout=retrieve_checkout,
                )
                if latest is handle:
                    await flow.wait_until_active(timeout=timeout)
                return latest
    except PaymentRequired:
        raise
    except APIError:
        raise
    except CloudError as exc:
        if exc.code == "payment_failed":
            raise
        raise PaymentOutcomeUnknown(resource, resource_id, resume_unknown) from None
    except Exception:
        raise PaymentOutcomeUnknown(resource, resource_id, resume_unknown) from None
