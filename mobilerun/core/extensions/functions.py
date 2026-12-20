"""Declare async extension functions and authorize typed dispatch."""

from __future__ import annotations

import inspect
import re
import warnings
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Mapping
from dataclasses import dataclass, field
from functools import wraps
from types import MethodType
from typing import Any, ParamSpec, TypeAlias, TypeVar, overload

from pydantic import BaseModel

from mobilerun.core.extensions.base import Extension
from mobilerun.core.extensions.helpers.arguments import argument_model, wire_arguments
from mobilerun.core.extensions.helpers.tool_input import tool_input_context
from mobilerun.errors.tools import ToolInvocationError
from mobilerun.models.context import JSONValue
from mobilerun.models.tool_call import ToolCallInfo
from mobilerun.utils.tools.dispatch import authorize_tool

P = ParamSpec("P")
R = TypeVar("R")
AtomicFactory: TypeAlias = Callable[
    [Callable[..., Awaitable[Any]]], Iterable[Callable[[], Awaitable[Any]]]
]


@dataclass(frozen=True)
class FunctionDeclaration:
    name: str
    description: str
    to_atomic: AtomicFactory | None = field(repr=False)


def function_name(method: Callable[..., Any], name: str | None = None) -> str:
    candidate = method.__name__ if name is None else name
    if not isinstance(candidate, str) or not re.fullmatch(
        r"[A-Za-z_][A-Za-z0-9_]*", candidate
    ):
        raise ValueError("Tool names must be ASCII identifiers")
    return candidate


def function_description(method: Callable[..., Any]) -> str:
    lines: list[str] = []
    for line in (inspect.getdoc(method) or "").splitlines():
        if not line.strip():
            break
        lines.append(line.strip())
    return " ".join(lines)


def get_function_declaration(method: object) -> FunctionDeclaration | None:
    metadata = getattr(method, "__mobilerun_function__", None)
    return metadata if isinstance(metadata, FunctionDeclaration) else None


def bind_atomic(
    alias: Callable[[], Awaitable[R]], arguments: Mapping[str, JSONValue]
) -> Callable[[], Awaitable[R]]:
    """Declare the canonical JSON arguments used by a zero-argument alias."""

    @wraps(alias)
    async def declared() -> R:
        return await alias()

    declared.__dict__["__mobilerun_atomic_binding__"] = (alias, dict(arguments))
    return declared


@overload
def tool(fn: Callable[P, Awaitable[R]], /) -> Callable[P, Coroutine[Any, Any, R]]: ...


@overload
def tool(
    *,
    name: str | None = None,
    description: str | None = None,
    to_atomic: AtomicFactory | None = None,
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Coroutine[Any, Any, R]]]: ...


def tool(
    fn: Callable[P, Awaitable[R]] | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    to_atomic: AtomicFactory | None = None,
) -> (
    Callable[P, Coroutine[Any, Any, R]]
    | Callable[[Callable[P, Awaitable[R]]], Callable[P, Coroutine[Any, Any, R]]]
):
    """Expose an async method, optionally replacing its tool with atomic aliases."""

    def decorate(
        method: Callable[P, Awaitable[R]],
    ) -> Callable[P, Coroutine[Any, Any, R]]:
        if not inspect.iscoroutinefunction(method):
            raise TypeError("Tool functions must be async")
        signature = inspect.signature(method)
        declaration = FunctionDeclaration(
            function_name(method, name),
            function_description(method) if description is None else description,
            to_atomic,
        )
        argument_schema: type[BaseModel] | None = None

        @wraps(method)
        async def guarded(*args: P.args, **kwargs: P.kwargs) -> R:
            nonlocal argument_schema
            bound = signature.bind(*args, **kwargs)
            receiver_parameter = next(iter(signature.parameters), None)
            receiver = (
                bound.arguments.get(receiver_parameter) if receiver_parameter else None
            )
            label = declaration.name
            recorder = None
            recording_name = None
            arguments: Mapping[str, object] | None = None
            if isinstance(receiver, Extension):
                label = f"{receiver.name}.{declaration.name}"
                authorize_tool(ToolCallInfo(label, label))
                recorder = receiver.recorder
                tool_input = tool_input_context.get()
                if tool_input is not None and tool_input[0] == MethodType(
                    guarded, receiver
                ):
                    recording_name, arguments = tool_input[1:]
                    # The input belongs only to this dispatch, not to calls it spawns.
                    tool_input_context.set(None)
            if recorder is not None:
                if arguments is None:
                    arguments = {
                        name: value
                        for name, value in bound.arguments.items()
                        if name != receiver_parameter
                    }
                    # Typed calls still work without a compilable tool schema.
                    try:
                        if arguments:
                            if argument_schema is None:
                                argument_schema = argument_model(
                                    MethodType(guarded, receiver), label
                                )
                            arguments = wire_arguments(argument_schema, arguments)
                    except Exception:
                        pass
                method_failed = False
                try:
                    async with recorder.record_extension(
                        recording_name or label, arguments
                    ) as outcome:
                        try:
                            result = await method(*args, **kwargs)
                        except Exception:
                            method_failed = True
                            raise
                        outcome.set_result(result)
                    return result
                except Exception as error:
                    if not method_failed:
                        raise
                    failure = ToolInvocationError.from_exception(
                        f"Tool '{label}' failed", error
                    )
                raise failure from None
            try:
                return await method(*args, **kwargs)
            except Exception as error:
                failure = ToolInvocationError.from_exception(
                    f"Tool '{label}' failed", error
                )
            # Raise outside the handler so raw provider errors are not chained.
            raise failure from None

        guarded.__dict__["__mobilerun_function__"] = declaration
        return guarded

    return decorate if fn is None else decorate(fn)


@overload
def function(
    fn: Callable[P, Awaitable[R]], /
) -> Callable[P, Coroutine[Any, Any, R]]: ...


@overload
def function(
    *,
    name: str | None = None,
    description: str | None = None,
    to_atomic: AtomicFactory | None = None,
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Coroutine[Any, Any, R]]]: ...


def function(
    fn: Callable[P, Awaitable[R]] | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    to_atomic: AtomicFactory | None = None,
) -> (
    Callable[P, Coroutine[Any, Any, R]]
    | Callable[[Callable[P, Awaitable[R]]], Callable[P, Coroutine[Any, Any, R]]]
):
    """Deprecated alias of ``tool``."""
    warnings.warn(
        "use @tool; @function is removed in mobilerun 2.0",
        DeprecationWarning,
        stacklevel=2,
    )
    if fn is None:
        return tool(name=name, description=description, to_atomic=to_atomic)
    return tool(fn)
