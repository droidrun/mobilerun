"""Translate webhook SDK failures without displaying request or response data."""

from collections.abc import Awaitable
from typing import TypeVar

import httpx
from mobilerun_core.domains.cloud import APIError

from mobilerun.clients.cloud.transport.error_mapper import CloudErrorMapper

T = TypeVar("T")


async def request_webhook(request: Awaitable[T], key: str) -> T:
    try:
        return await request
    except (APIError, httpx.HTTPError) as exc:
        error = CloudErrorMapper.from_exception(exc, key)
    # Drop the raw response and request (which can contain the URL or secret).
    raise error from None
