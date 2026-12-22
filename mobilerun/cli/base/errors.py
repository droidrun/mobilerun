"""Render command failures without leaking unexpected exception details."""

import asyncio
import re
import traceback
from collections.abc import Iterator
from contextlib import contextmanager

import click
import httpx
from mobilerun_core.errors import CloudCredentialsRequired, DeviceDisconnectedError
from mobilerun_sdk import APIError

from mobilerun.cli.base import render
from mobilerun.config.settings import RETRY_AFTER
from mobilerun.errors.base import CloudError, MobilerunError


@contextmanager
def render_annotated_cancellation() -> Iterator[None]:
    """Show recovery notes before asyncio or Click translates the interrupt."""
    try:
        yield
    except (asyncio.CancelledError, KeyboardInterrupt) as exc:
        if getattr(exc, "__notes__", ()):
            render_error(exc)
        raise


def _line(value: object) -> str:
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", str(value))
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())


def safe_error_message(error: BaseException) -> str:
    """Return the same sanitized message shown for an error without rendering it."""
    if isinstance(error, (asyncio.CancelledError, KeyboardInterrupt)):
        return "Cancelled."
    if isinstance(error, CloudCredentialsRequired) or isinstance(
        error.__cause__, CloudCredentialsRequired
    ):
        return "Not logged in. Run `mobilerun account login` or set MOBILERUN_API_KEY."
    if isinstance(error, TimeoutError) and not isinstance(error, MobilerunError):
        return _line(error) or "Timed out"
    if isinstance(error, ExceptionGroup):
        return _line(error.message)
    if isinstance(error, DeviceDisconnectedError):
        return "Device disconnected. Reconnect before retrying."
    if isinstance(error, APIError):
        sdk_status = getattr(error, "status_code", None)
        return f"{type(error).__name__}{f' (HTTP {sdk_status})' if sdk_status else ''}: {error}"
    if isinstance(error, httpx.HTTPStatusError):
        response = error.response
        message = f"Cloud request failed (HTTP {response.status_code})."
        retry_after = response.headers.get("Retry-After", "").strip()
        if RETRY_AFTER.fullmatch(retry_after):
            message += f" Retry-After: {retry_after}."
        return message
    error_module = type(error).__module__
    if (
        isinstance(error, (MobilerunError, click.ClickException))
        or error_module == "mobilerun_core.errors"
        or error_module.startswith("mobilerun_core.errors.")
    ):
        return _line(error)
    return "unexpected failure (use --debug for details)"


def render_error(error: BaseException, debug: bool = False) -> None:
    if debug:
        traceback.print_exception(error)
        return
    pending = [error]
    seen: set[int] = set()
    failures: list[BaseException] = []
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        failures.append(current)
        if isinstance(current, BaseExceptionGroup):
            pending.extend(reversed(current.exceptions))
        if current.__cause__ is not None:
            pending.append(current.__cause__)
    sdk_error = next((exc for exc in failures if isinstance(exc, APIError)), None)
    group_children: tuple[BaseException, ...] = ()
    if sdk_error is not None:
        # Wrappers can copy the raw HTTP error into their own messages.
        click.echo(f"Error: {safe_error_message(sdk_error)}", err=True)
    elif isinstance(error, ExceptionGroup) and not isinstance(
        error.__cause__, CloudCredentialsRequired
    ):
        click.echo(safe_error_message(error), err=True)
        group_children = error.exceptions
    else:
        click.echo(f"Error: {safe_error_message(error)}", err=True)
    for current in failures:
        if isinstance(current, CloudError) and current.resource_id is not None:
            click.echo(f"Cloud resource ID: {current.resource_id}", err=True)
        notes = getattr(current, "__notes__", ())
        if current in group_children:
            label = f"{_line(notes[0])}: " if notes else ""
            render.error(f"{label}{safe_error_message(current)}")
            notes = notes[1:]
        for note in notes:
            click.echo(_line(note), err=True)
