"""Translate webhook SDK failures without displaying request or response data."""

import re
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


def _registration_error(body: object) -> CloudValidationError:
    # Match only known service messages. Never render untrusted response text.
    message = body.get("message") if isinstance(body, dict) else None
    reasons = {
        "eventTypes contains an unknown or non-webhook-deliverable type": "The filter contains an unknown or non-webhook-deliverable event type.",
        "url is not a valid absolute URL": "The destination is not a valid absolute URL.",
        "url scheme must be http or https": "The destination needs an HTTPS URL.",
        "url must not contain userinfo (user:pass@…)": "Remove the username or password from the URL.",
        "url must not contain a fragment (#…)": "Remove the URL fragment.",
    }
    reason = "The service rejected this registration; unrecognized details were withheld for privacy."
    if isinstance(message, str):
        if re.fullmatch(r"endpoint limit reached \([0-9]+ per org\)", message):
            reason = "The organization has reached its webhook endpoint limit."
        else:
            reason = reasons.get(message, reason)
    return CloudValidationError(
        f"Register webhook failed (HTTP 400). {reason}",
        operation="Register webhook",
        status=400,
    )


async def request_webhook(request: Awaitable[T], operation: str) -> T:
    try:
        return await request
    except (APIError, httpx.HTTPError) as exc:
        error = CloudErrorMapper.from_exception(exc, operation)
        if operation == "Register webhook" and isinstance(exc, APIStatusError):
            if exc.status_code == 400:
                error = _registration_error(exc.body)
            elif isinstance(exc.body, dict):
                code = exc.body.get("code")
                if (
                    exc.status_code == 409
                    and code == "conflict"
                    and exc.body.get("message")
                    == "a webhook for this URL already exists"
                ):
                    error = CloudConflict(
                        operation=operation, status=409, code="webhook_duplicate_url"
                    )
                elif (
                    exc.status_code == 409 and code == "idempotency_request_in_progress"
                ):
                    error = CloudConflict(
                        operation=operation,
                        status=409,
                        code="webhook_registration_in_progress",
                    )
                elif (
                    exc.status_code == 404
                    and code == "not_found"
                    and exc.response.headers.get("Idempotent-Replayed") == "true"
                ):
                    error = CloudResourceNotFound(
                        operation=operation, status=404, code="webhook_replay_deleted"
                    )
    # Drop the raw response and request (which can contain the URL or secret).
    raise error from None
