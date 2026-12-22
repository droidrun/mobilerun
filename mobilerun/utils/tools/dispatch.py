"""Task-local authorization and tool dispatch hooks."""

from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import TypeVar

from mobilerun.models.tool_call import ToolCall, ToolCallInfo, ToolEvent

R = TypeVar("R")
BeforeToolHook = Callable[[ToolCall], Awaitable[None]]
AfterToolHook = Callable[[ToolEvent], Awaitable[None]]

_guards: ContextVar[tuple[Callable[[ToolCallInfo], None], ...]] = ContextVar(
    "tool_guards", default=()
)
_hooks: ContextVar[tuple[tuple[BeforeToolHook | None, AfterToolHook | None], ...]] = (
    ContextVar("tool_hooks", default=())
)


@contextmanager
def tool_dispatch_guard(predicate: Callable[[ToolCallInfo], None]) -> Iterator[None]:
    """Run a value-free, task-local authorization check before tool dispatch."""
    token = _guards.set((*_guards.get(), predicate))
    try:
        yield
    finally:
        _guards.reset(token)


def authorize_tool(info: ToolCallInfo) -> None:
    for predicate in _guards.get():
        predicate(info)


@asynccontextmanager
async def tool_hooks(
    *, before: BeforeToolHook | None = None, after: AfterToolHook | None = None
) -> AsyncIterator[None]:
    """Observe tool dispatch in this task and its children, isolated from other tasks.

    Before hooks run from outer to inner. After hooks run in reverse order,
    including on tool failure and cancellation. A failing before hook stops
    dispatch and unwinds the hook pairs already entered. After hooks cannot
    hide the original failure. If only after hooks fail, the first failure
    propagates after the other callbacks have run. Nested tools dispatch through
    the hooks again. Timestamps bracket the invocation and match if a before
    hook stops dispatch. Authorization runs first. With no hooks, dispatch
    skips call factories, argument projection and timestamps.
    """
    if before is None and after is None:
        yield
        return
    token = _hooks.set((*_hooks.get(), (before, after)))
    try:
        yield
    finally:
        _hooks.reset(token)


async def run_tool(
    call: ToolCall | Callable[[], ToolCall], invoke: Callable[[], Awaitable[R]]
) -> R:
    """Invoke an authorized tool exactly once, building its call lazily if supplied."""
    hooks = _hooks.get()
    if not hooks:
        return await invoke()
    if callable(call):
        call = call()
    started = None
    after_hooks: list[AfterToolHook] = []
    result = None
    failure = None
    try:
        for before, after in hooks:
            if before is not None:
                await before(call)
            if after is not None:
                after_hooks.append(after)
        started = datetime.now(UTC)
        result = await invoke()
        return result
    except BaseException as error:
        failure = error
        raise
    finally:
        if after_hooks:
            finished = datetime.now(UTC)
            event = ToolEvent(call, started or finished, finished, result, failure)
            after_failure = None
            for after_hook in reversed(after_hooks):
                try:
                    await after_hook(event)
                except BaseException as error:
                    if after_failure is None:
                        after_failure = error
            if failure is None and after_failure is not None:
                raise after_failure
