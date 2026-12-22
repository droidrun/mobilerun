"""Preserve recovery details for allocated purchases."""

from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def preserve_purchase(resource: str, resource_id: str) -> Iterator[None]:
    """Attach the new purchase ID when its initial connection fails."""
    try:
        yield
    except BaseException as exc:
        exc.__dict__["resource_id"] = resource_id
        exc.add_note(
            f"Check {resource} {resource_id} in your account and release it if unwanted."
        )
        raise
