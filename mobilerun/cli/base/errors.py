"""Render command failures without leaking unexpected exception details."""

import re
import traceback

import click
import httpx
from mobilerun_core import (
    ActionHookError,
    ActionHooksAlreadyInstalledError,
    AppArtifactError,
    AppOperationError,
    CloudLifecycleError,
    DeviceDisconnectedError,
    EmulatorError,
    FileOperationError,
    FocusUnknown,
    HitlDenied,
    NoFocusedInput,
    PortalError,
    ProxyOperationError,
    SecretInputRejected,
    StaleElement,
    UnsupportedOperation,
)
from mobilerun_core.errors import CloudRequestError

from mobilerun.cli.base import render
from mobilerun.errors.base import MobilerunError
from mobilerun.errors.cloud import CloudAuthRequired

_CORE_ERRORS = (
    ActionHookError,
    ActionHooksAlreadyInstalledError,
    AppArtifactError,
    AppOperationError,
    CloudLifecycleError,
    CloudRequestError,
    DeviceDisconnectedError,
    EmulatorError,
    FileOperationError,
    FocusUnknown,
    HitlDenied,
    NoFocusedInput,
    PortalError,
    ProxyOperationError,
    SecretInputRejected,
    StaleElement,
    UnsupportedOperation,
)
_STATUS_HINTS = {
    400: "Check the supplied parameters.",
    401: "Run `mobilerun account login` again or check MOBILERUN_API_KEY.",
    403: "Check your credentials' permissions and resource ownership.",
    404: "Check the resource ID with the corresponding list command.",
    409: "Check the resource state and resolve the conflict before retrying.",
    422: "Check the input fields and validation details.",
    429: "Wait before retrying; follow Retry-After when provided.",
}
_VALIDATION_REASONS = {
    "missing": "A required field is missing",
    "uuid_parsing": "An ID is not a valid UUID",
    "string_type": "A field must be text",
    "int_parsing": "A field must be an integer",
    "bool_parsing": "A field must be a boolean",
}
_RETRY_AFTER = re.compile(
    r"[0-9]{1,10}|(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun), [0-9]{2} "
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) "
    r"[0-9]{4} [0-9]{2}:[0-9]{2}:[0-9]{2} GMT"
)


def _line(value: object) -> str:
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", str(value))
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())


def safe_error_message(error: BaseException) -> str:
    """Return the same sanitized message shown for an error without rendering it."""
    if isinstance(error, CloudAuthRequired) or isinstance(
        error.__cause__, CloudAuthRequired
    ):
        return "Not logged in. Run `mobilerun account login` or set MOBILERUN_API_KEY."
    if isinstance(error, TimeoutError) and not isinstance(error, MobilerunError):
        return _line(error) or "Timed out"
    if isinstance(error, ExceptionGroup):
        return _line(error.message)
    if isinstance(error, DeviceDisconnectedError):
        return "Device disconnected. Reconnect before retrying."
    if isinstance(
        error, (CloudLifecycleError, CloudRequestError, httpx.HTTPStatusError)
    ):
        parts: list[str] = []
        if isinstance(error, httpx.HTTPStatusError):
            response = error.response
            status = response.status_code
            parts.append(f"Cloud request failed (HTTP {status}).")
            retry_after = response.headers.get("Retry-After", "").strip()
            if _RETRY_AFTER.fullmatch(retry_after):
                parts.append(f"Retry-After: {retry_after}.")
            if status in {400, 422} and response.is_stream_consumed:
                # Never echo server messages, field names, or submitted values.
                try:
                    body = response.json() if len(response.content) <= 65536 else None
                except (ValueError, RecursionError, httpx.ResponseNotRead):
                    body = None
                details = (
                    body.get("details", body.get("detail"))
                    if isinstance(body, dict)
                    else None
                )
                if isinstance(details, list) and details:
                    reasons = []
                    for entry in details[:5]:
                        code = entry.get("type") if isinstance(entry, dict) else None
                        reason = (
                            _VALIDATION_REASONS.get(code)
                            if isinstance(code, str)
                            else None
                        )
                        reasons.append(reason or "A field failed validation")
                    if len(details) > 5:
                        reasons.append(f"{len(details) - 5} more")
                    parts.append(f"Validation: {'; '.join(reasons)}.")
        else:
            parts.append(_line(error))
            status = error.status_code
            cause = error if isinstance(error, CloudRequestError) else error.__cause__
            if isinstance(cause, CloudRequestError):
                if cause.facts.invalid_device_id:
                    parts.append("Pass a valid cloud device ID.")
                if cause.facts.kind in {"connection", "timeout"}:
                    parts.append("Check your network and cloud base URL.")
        if status in _STATUS_HINTS:
            parts.append(_STATUS_HINTS[status])
        elif status is not None and 500 <= status < 600:
            parts.append("Retry later or contact support.")
        return " ".join(parts)
    if isinstance(error, (MobilerunError, click.ClickException, *_CORE_ERRORS)):
        return _line(error)
    return "unexpected failure (use --debug for details)"


def render_error(error: BaseException, debug: bool = False) -> None:
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, httpx.HTTPStatusError):
            # Wrappers can copy the raw HTTP error into their own messages.
            click.echo(f"Error: {safe_error_message(current)}", err=True)
            return
        if isinstance(current, BaseExceptionGroup):
            pending.extend(reversed(current.exceptions))
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        elif (
            debug
            and not current.__suppress_context__
            and current.__context__ is not None
        ):
            pending.append(current.__context__)
    if debug:
        traceback.print_exception(error)
    elif isinstance(error, CloudAuthRequired) or isinstance(
        error.__cause__, CloudAuthRequired
    ):
        click.echo(f"Error: {safe_error_message(error)}", err=True)
    elif isinstance(error, ExceptionGroup):
        click.echo(safe_error_message(error), err=True)
        for cause in error.exceptions:
            # Exception notes exist only after add_note has been called.
            notes = getattr(cause, "__notes__", [])
            label = f"{_line(notes[0])}: " if notes else ""
            message = (
                safe_error_message(cause)
                if isinstance(cause, (MobilerunError, *_CORE_ERRORS))
                else "Unexpected error (use --debug for details)"
            )
            render.error(f"{label}{message}")
    else:
        click.echo(f"Error: {safe_error_message(error)}", err=True)
