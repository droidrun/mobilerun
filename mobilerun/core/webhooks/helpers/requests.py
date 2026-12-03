"""Translate webhook SDK failures without displaying request or response data."""

from collections.abc import Awaitable
from typing import TypeVar

import httpx
from mobilerun_sdk import APIError, APIStatusError

from mobilerun.clients.cloud.errors import CloudErrorMapper
from mobilerun.errors.cloud import (
    CloudConflict,
    CloudResourceNotFound,
    CloudValidationError,
)

T = TypeVar("T")


async def request_webhook(request: Awaitable[T], operation: str) -> T:
    try:
        return await request
    except (APIError, httpx.HTTPError) as exc:
        error = CloudErrorMapper.from_exception(exc, operation)
        if operation == "Register webhook" and isinstance(exc, APIStatusError):
            status = exc.status_code
            # Core does not surface webhook codes. Only match the known wire values.
            body = exc.body
            code = body.get("code") if isinstance(body, dict) else None
            if status == 400:
                error = CloudValidationError(operation=operation, status=status)
            elif status == 409 and code == "idempotency_request_in_progress":
                error = CloudConflict(
                    operation=operation,
                    status=status,
                    code="webhook_registration_in_progress",
                )
            elif (
                status == 404
                and code == "not_found"
                and exc.response.headers.get("Idempotent-Replayed") == "true"
            ):
                error = CloudResourceNotFound(
                    operation=operation, status=status, code="webhook_replay_deleted"
                )
    # Drop the raw response and request (which can contain the URL or secret).
    raise error from None
