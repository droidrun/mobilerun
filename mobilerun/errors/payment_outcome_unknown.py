"""A purchase whose payment outcome cannot safely be inferred."""

from collections.abc import Awaitable, Callable
from typing import Generic, TypeVar

from .base import CloudError

T = TypeVar("T")


class PaymentOutcomeUnknown(CloudError, Generic[T]):
    """Keep the purchase and allow its activation wait to be resumed."""

    def __init__(
        self, resource: str, resource_id: str, resume: Callable[[float], Awaitable[T]]
    ) -> None:
        self.resource = resource
        self._resume = resume
        super().__init__(
            f"Payment outcome unknown for {resource} {resource_id}; check payment "
            "in the dashboard and release it if unwanted. Call wait_until_paid() "
            "to resume waiting.",
            resource_id=resource_id,
        )

    async def wait_until_paid(self, timeout: float = 600) -> T:
        """Resume waiting on the same open run."""
        return await self._resume(timeout)
