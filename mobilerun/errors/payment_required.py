"""Resumable payment request for an allocated purchase."""

from collections.abc import Awaitable, Callable
from typing import Generic, TypeVar

from mobilerun.models.checkout import Checkout

from .base import CloudError

T = TypeVar("T")


class PaymentRequired(CloudError, Generic[T]):
    def __init__(
        self, checkout: Checkout, resume: Callable[[float], Awaitable[T]]
    ) -> None:
        self.checkout = checkout
        self._resume = resume
        self.resource = checkout.resource
        self.resource_id = checkout.resource_id
        self.payment_url = checkout.url
        self.checkout_expires_at = checkout.expires_at
        super().__init__(
            code="payment_required",
            resource_id=checkout.resource_id,
        )

    async def wait_until_paid(self, timeout: float = 600) -> T:
        """Wait for activation without cancelling the pending resource on timeout."""
        return await self._resume(timeout)
