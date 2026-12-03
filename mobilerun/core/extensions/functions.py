"""Declare async extension functions and authorize typed dispatch."""

from __future__ import annotations

import inspect
import re
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import wraps
from typing import Any, ParamSpec, TypeAlias, TypeVar, overload

from mobilerun.core.extensions.base import Extension
from mobilerun.errors.tools import ToolInvocationError
from mobilerun.models.context import JSONValue
from mobilerun.models.tool_call import ToolCallInfo
from mobilerun.utils.tools.dispatch import authorize_tool
from mobilerun.utils.tools.redaction import tool_secret_scope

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
    sensitive_parameters: frozenset[str]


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
def function(
    fn: Callable[P, Awaitable[R]], /
) -> Callable[P, Coroutine[Any, Any, R]]: ...


@overload
def function(
    *,
    name: str | None = None,
    description: str | None = None,
    to_atomic: AtomicFactory | None = None,
    sensitive_parameters: Sequence[str] = (),
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Coroutine[Any, Any, R]]]: ...


def function(
    fn: Callable[P, Awaitable[R]] | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    to_atomic: AtomicFactory | None = None,
    sensitive_parameters: Sequence[str] = (),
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
        sensitive = frozenset(sensitive_parameters)
        if sensitive - signature.parameters.keys():
            raise TypeError("Unknown sensitive tool parameter")
        if any(
            signature.parameters[key].default is not inspect.Parameter.empty
            for key in sensitive
        ):
            raise TypeError("Sensitive tool parameters cannot declare a default")
        declaration = FunctionDeclaration(
            function_name(method, name),
            function_description(method) if description is None else description,
            to_atomic,
            sensitive,
        )

        @wraps(method)
        async def guarded(*args: P.args, **kwargs: P.kwargs) -> R:
            bound = signature.bind(*args, **kwargs)
            receiver = next(iter(bound.arguments.values()), None)
            label = declaration.name
            if isinstance(receiver, Extension):
                label = f"{receiver.name}.{declaration.name}"
                authorize_tool(ToolCallInfo(label, label, sensitive))
            try:
                with tool_secret_scope(bound.arguments, sensitive):
                    return await method(*args, **kwargs)
            except Exception:
                pass
            # Raise outside the handler so raw provider errors are not chained.
            raise ToolInvocationError(f"Tool '{label}' failed") from None

        guarded.__dict__["__mobilerun_function__"] = declaration
        return guarded

    return decorate if fn is None else decorate(fn)
