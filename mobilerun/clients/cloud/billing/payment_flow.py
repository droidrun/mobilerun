"""Payment and provisioning polling shared by cloud billing."""

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from typing import TypeVar

from mobilerun.config.settings import AWAITING_PAYMENT_STATUSES, TIMEOUT_MESSAGE
from mobilerun.errors import CloudError, PaymentRequired
from mobilerun.models.checkout import (
    Checkout,
    CheckoutCallback,
    PaymentSnapshot,
)

T = TypeVar("T")


@dataclass(frozen=True)
class PaymentFlow:
    """Wait for checkout and activation through resource-specific operations."""

    resource: str
    resource_id: str
    retrieve: Callable[[], Awaitable[PaymentSnapshot]]
    awaiting: frozenset[str] = AWAITING_PAYMENT_STATUSES
    preparing: frozenset[str] = frozenset()
    active: frozenset[str] = frozenset({"active"})
    provisioning: frozenset[str] = frozenset({"provisioning"})
    failed: frozenset[str] = frozenset(
        {"billing_error", "archived", "failed", "expired", "error", "ended"}
    )
    has_required_fields: Callable[[], bool] | None = None

    async def wait_until_active(self, *, timeout: float = 600) -> PaymentSnapshot:
        """Wait for payment and provisioning without changing ownership."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        attempt = 0
        try:
            if timeout <= 0:
                raise TimeoutError
            async with asyncio.timeout(timeout):
                while True:
                    state = await self.retrieve()
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        raise TimeoutError
                    if state.status in self.active:
                        if (
                            self.has_required_fields is None
                            or self.has_required_fields()
                        ):
                            return state
                    elif (
                        state.status
                        not in self.awaiting | self.preparing | self.provisioning
                    ):
                        raise CloudError(
                            code=(
                                "payment_failed"
                                if state.status in self.failed
                                else "request_failed"
                            ),
                            status=state.status,
                            resource_id=self.resource_id,
                        )
                    await asyncio.sleep(min((1, 2, 3, 5)[min(attempt, 3)], remaining))
                    attempt += 1
        except TimeoutError as exc:
            raise TimeoutError(
                TIMEOUT_MESSAGE.format(
                    resource=self.resource, resource_id=self.resource_id
                )
            ) from exc

    async def wait_for_payment(
        self,
        initial: PaymentSnapshot,
        *,
        resume: Callable[[Checkout, float], Awaitable[T]],
        on_checkout: CheckoutCallback | None = None,
        previous_url: str | None = None,
        timeout: float = 600,
        checkout_timeout: float = 30,
        retrieve_checkout: Callable[[], Awaitable[PaymentSnapshot]] | None = None,
    ) -> PaymentSnapshot:
        """Find checkout and hand it to the caller, or raise a resumable error."""
        if initial.status not in self.awaiting | self.preparing:
            return initial
        state = initial
        loop = asyncio.get_running_loop()
        deadline = loop.time() + checkout_timeout
        attempt = 0
        try:
            if retrieve_checkout is not None:
                async with asyncio.timeout(checkout_timeout):
                    state = await retrieve_checkout()
            while True:
                if state.status in self.awaiting and state.url:
                    if state.url == previous_url:
                        return await self.wait_until_active(timeout=timeout)
                    checkout = Checkout(
                        state.url, state.expires_at, self.resource, self.resource_id
                    )
                    if on_checkout is None:
                        raise PaymentRequired(checkout, partial(resume, checkout))
                    async with asyncio.timeout(timeout):
                        result = on_checkout(checkout)
                        if inspect.isawaitable(result):
                            await result
                        return await self.wait_until_active(timeout=timeout)
                if state.status in self.active or (
                    (initial.status in self.preparing or retrieve_checkout is not None)
                    and state.status in self.provisioning
                ):
                    return state
                if (
                    state.status
                    not in self.awaiting | self.preparing | self.provisioning
                ):
                    raise CloudError(
                        code=(
                            "payment_failed"
                            if state.status in self.failed
                            else "request_failed"
                        ),
                        status=state.status,
                        resource_id=self.resource_id,
                    )
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise TimeoutError
                async with asyncio.timeout(remaining):
                    await asyncio.sleep(min((1, 2, 3, 5)[min(attempt, 3)], remaining))
                    state = await (retrieve_checkout or self.retrieve)()
                attempt += 1
        except TimeoutError as exc:
            raise TimeoutError(
                TIMEOUT_MESSAGE.format(
                    resource=self.resource, resource_id=self.resource_id
                )
            ) from exc
