"""Shared, presentation-free checkout polling for cloud resources."""

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypeVar

from mobilerun.errors import CloudAPIError, PaymentRequired
from mobilerun.models.checkout import (
    AWAITING_PAYMENT_STATUSES,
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
                    if state.status in self.active:
                        return state
                    if (
                        state.status
                        not in self.awaiting | self.preparing | self.provisioning
                    ):
                        raise CloudAPIError(code="payment_failed", status=state.status)
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        raise TimeoutError
                    await asyncio.sleep(min((1, 2, 3, 5)[min(attempt, 3)], remaining))
                    attempt += 1
        except TimeoutError as exc:
            raise TimeoutError(
                f"Timed out waiting for {self.resource} {self.resource_id}; check the dashboard."
            ) from exc

    async def wait_for_payment(
        self,
        initial: PaymentSnapshot,
        *,
        resume: Callable[[float], Awaitable[T]],
        on_checkout: CheckoutCallback | None = None,
        timeout: float = 600,
        checkout_timeout: float = 30,
    ) -> PaymentSnapshot:
        """Find checkout and hand it to the caller, or raise a resumable error."""
        if initial.status not in self.awaiting | self.preparing:
            return initial
        state = initial
        loop = asyncio.get_running_loop()
        deadline = loop.time() + checkout_timeout
        attempt = 0
        try:
            while True:
                if state.status in self.awaiting and state.url:
                    checkout = Checkout(
                        state.url, state.expires_at, self.resource, self.resource_id
                    )
                    if on_checkout is None:
                        raise PaymentRequired(checkout, resume)
                    async with asyncio.timeout(timeout):
                        result = on_checkout(checkout)
                        if inspect.isawaitable(result):
                            await result
                        return await self.wait_until_active(timeout=timeout)
                if state.status in self.active or (
                    initial.status in self.preparing
                    and state.status in self.provisioning
                ):
                    return state
                if (
                    state.status
                    not in self.awaiting | self.preparing | self.provisioning
                ):
                    raise CloudAPIError(code="checkout_missing", status=state.status)
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise TimeoutError
                async with asyncio.timeout(remaining):
                    await asyncio.sleep(min((1, 2, 3, 5)[min(attempt, 3)], remaining))
                    state = await self.retrieve()
                attempt += 1
        except (TimeoutError, asyncio.CancelledError, KeyboardInterrupt) as exc:
            if isinstance(exc, TimeoutError):
                raise TimeoutError(
                    f"Timed out waiting for {self.resource} {self.resource_id}; check the dashboard."
                ) from exc
            exc.add_note(f"Check {self.resource} {self.resource_id} in the dashboard.")
            raise
        except Exception as exc:
            if not isinstance(exc, PaymentRequired):
                # The APIs cannot atomically cancel only an unpaid checkout.
                # Even an awaiting-payment snapshot can lag a successful charge.
                exc.add_note(
                    f"Check {self.resource} {self.resource_id} in the dashboard."
                )
            raise
