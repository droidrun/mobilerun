"""Strip SDK exception chains at the public account boundary."""

from collections.abc import Awaitable
from typing import TypeVar

from mobilerun.errors.cloud import CloudAPIError

T = TypeVar("T")


async def account_call(operation: Awaitable[T]) -> T:
    """Preserve the mapped error without exposing SDK responses or credentials."""
    try:
        return await operation
    except CloudAPIError as error:
        safe = error
    safe.__context__ = None
    raise safe.with_traceback(None) from None
