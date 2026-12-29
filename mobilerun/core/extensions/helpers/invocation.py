"""Sanitize tool failures after observers receive the original error."""

from collections.abc import Awaitable, Callable
from typing import TypeVar

from mobilerun.errors.tools import ToolInvocationError
from mobilerun.models.tool_call import ToolCall
from mobilerun.utils.tools.dispatch import run_tool

R = TypeVar("R")


async def run_sanitized(
    label: str, call: Callable[[], ToolCall], invoke: Callable[[], Awaitable[R]]
) -> R:
    """Run hooks around the tool and sanitize only errors from the tool itself."""
    raised: list[Exception] = []

    async def observed() -> R:
        try:
            return await invoke()
        except Exception as error:
            raised.append(error)
            raise

    try:
        return await run_tool(call, observed)
    except Exception as error:
        if not raised or error is not raised[0]:
            raise
        failure = ToolInvocationError.from_exception(f"Tool '{label}' failed", error)
    raised.clear()
    raise failure from None
