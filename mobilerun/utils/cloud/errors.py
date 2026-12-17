"""Strip SDK exception chains at the public account boundary."""

from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from typing import TypeVar

from mobilerun.errors.cloud import CloudAPIError, PaymentRequired

T = TypeVar("T")


async def account_call(operation: Awaitable[T]) -> T:
    """Preserve the mapped error without exposing SDK responses or credentials."""
    try:
        return await operation
    except CloudAPIError as error:
        safe = error
    safe.__context__ = None
    raise safe.with_traceback(None) from None


@contextmanager
def resource_recovery(
    resource: str, resource_id: Callable[[], str | None]
) -> Iterator[None]:
    """Keep the known cloud resource ID on errors without changing their type."""
    try:
        yield
    except PaymentRequired:
        raise
    except BaseException as error:
        if known_id := resource_id():
            note = f"Check {resource} {known_id} in the dashboard for status and release options."
            if isinstance(error, CloudAPIError):
                error.resource_id = known_id
            if isinstance(error, TimeoutError) and known_id not in str(error):
                timeout = TimeoutError(
                    f"Timed out waiting for {resource} {known_id}; check the dashboard."
                )
                timeout.add_note(note)
                raise timeout from None
            error.add_note(note)
        raise
