"""Distinguish a lost SDK create response from a known allocation."""

from collections.abc import Iterator
from contextlib import contextmanager

from mobilerun_sdk import APIConnectionError


@contextmanager
def report_unknown_creation() -> Iterator[None]:
    """Add inventory guidance to a lost response unless core has a receipt."""
    try:
        yield
    except (TimeoutError, APIConnectionError) as exc:
        receipt_known = any(
            note.startswith(
                ("Created cloud resource ID: ", "Cloud create returned device ")
            )
            for note in getattr(exc, "__notes__", ())
        )
        if not receipt_known:
            exc.add_note("Creation outcome unknown; check inventory before retrying.")
        raise
