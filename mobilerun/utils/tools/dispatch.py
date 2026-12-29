"""Task-local authorization and tool dispatch hooks."""

from asyncio import CancelledError
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TypeVar

from mobilerun.models.tool_call import ToolCall, ToolCallInfo, ToolEvent

R = TypeVar("R")
BeforeToolHook = Callable[[ToolCall], Awaitable[None]]
AfterToolHook = Callable[[ToolEvent], Awaitable[None]]

_guards: ContextVar[tuple[Callable[[ToolCallInfo], None], ...]] = ContextVar(
    "tool_guards", default=()
)


@dataclass(eq=False)
class _HookPair:
    before: BeforeToolHook | None
    after: AfterToolHook | None
    active: bool = True


_hooks: ContextVar[tuple[_HookPair, ...]] = ContextVar("tool_hooks", default=())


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
    """Observe dispatch in this task and children started during this scope.

    Before hooks run outer to inner, after hooks in reverse, even on failure
    or cancellation. A failing before hook stops dispatch and unwinds entered
    pairs. Cancellation propagates. Otherwise the tool error takes precedence
    over after errors. If only an after hook failed, the tool already ran.
    Nested calls run hooks again. Timestamps bracket invocation and match when
    a before hook refuses it. Authorization runs first. With no hooks, dispatch
    skips call factories, argument projection and timestamps.
    Arguments, result and exception are original values and can contain secrets.
    """
    if before is None and after is None:
        yield
        return
    pair = _HookPair(before, after)
    _hooks.set((*[item for item in _hooks.get() if item.active], pair))
    try:
        yield
    finally:
        pair.active = False
        _hooks.set(tuple(item for item in _hooks.get() if item is not pair))


async def run_tool(
    call: ToolCall | Callable[[], ToolCall], invoke: Callable[[], Awaitable[R]]
) -> R:
    """Invoke an authorized tool exactly once, building its call lazily if supplied."""
    hooks = [pair for pair in _hooks.get() if pair.active]
    if not hooks:
        return await invoke()
    if callable(call):
        call = call()
    started = result = failure = None
    after_hooks: list[AfterToolHook] = []
    try:
        for pair in hooks:
            if pair.before is not None:
                await pair.before(call)
            if pair.after is not None:
                after_hooks.append(pair.after)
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
                    if after_failure is None or isinstance(error, CancelledError):
                        after_failure = error
            if after_failure is not None:
                if failure is None or isinstance(after_failure, CancelledError):
                    raise after_failure
                BaseException.add_note(failure, "A tool after hook also failed.")
