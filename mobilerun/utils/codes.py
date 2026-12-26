"""Verification-code extraction and polling."""

import asyncio
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

_CODE = re.compile(r"(?<!\d)\d{4,8}(?!\d)")


def extract_code(text: str | None) -> str | None:
    match = _CODE.search(text or "")
    return match.group() if match else None


async def wait_for_code(
    fetch: Callable[[str | None], Awaitable[str | None]],
    *,
    timeout: float = 60,
    sender: str | None = None,
) -> str:
    """Poll an async fetch(sender) returning a code or None."""
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Timed out waiting for verification code")
        try:
            code = await asyncio.wait_for(fetch(sender), remaining)
        except TimeoutError:
            raise TimeoutError("Timed out waiting for verification code") from None
        if code:
            return code
        await asyncio.sleep(min(1, max(0, deadline - time.monotonic())))


async def wait_for_otp(
    mailbox: Any, *, sender: str | None = None, timeout: float = 120
) -> str:
    """Wait for a new verification code, optionally from one sender."""
    options = {} if sender is None else {"sender": sender}
    return (await mailbox.wait_for_otp(timeout=timeout, **options)).code
