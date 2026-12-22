"""Validated tool invocation and its JSON schema descriptor."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, cast

from pydantic import BaseModel, TypeAdapter

from mobilerun.core.extensions.helpers.tool_input import tool_input_context
from mobilerun.errors.tools import ToolArgumentsError, ToolInvocationError
from mobilerun.models.context import JSONValue
from mobilerun.models.tool_call import ToolCall, ToolCallInfo
from mobilerun.utils.tools.dispatch import authorize_tool, run_tool


@dataclass(frozen=True)
class Tool:
    """A callable tool with JSON schemas and value-free call metadata."""

    name: str
    canonical_name: str
    description: str = field(repr=False)
    input_schema: dict[str, Any] = field(repr=False)
    output_schema: dict[str, Any] = field(repr=False)
    _arguments: type[BaseModel] = field(repr=False)
    _returns: TypeAdapter[Any] = field(repr=False)
    _call: Callable[..., Awaitable[Any]] = field(repr=False)
    _atomic: bool = field(repr=False)
    _bound_json: str | None = field(default=None, repr=False)
    _record_as: tuple[str, Mapping[str, object]] | None = field(
        default=None, repr=False
    )

    @property
    def is_atomic(self) -> bool:
        """Whether this is an expanded alias, even if its name matches its parent."""
        return self._atomic

    @property
    def bound_arguments(self) -> Mapping[str, JSONValue] | None:
        """Read-only snapshot of validated wire arguments for an alias."""
        return (
            None
            if self._bound_json is None
            else MappingProxyType(json.loads(self._bound_json))
        )

    async def invoke(self, arguments: Mapping[str, object]) -> JSONValue:
        """Validate JSON arguments, call once, and return a JSON-safe result."""
        parsed = self.validate_arguments(arguments)
        if not self._atomic:
            # Keep the original wire keys and omit defaults in recordings,
            # without changing the validated values delivered to Python.
            wire = self._record_as or (self.canonical_name, arguments)
            token = tool_input_context.set((self._call, self.name, *wire))
            try:
                result = await self._call(**dict(parsed))
            finally:
                tool_input_context.reset(token)
        else:
            result = await self._invoke_atomic()
        return self._serialize(result)

    def validate_arguments(self, arguments: Mapping[str, object]) -> BaseModel:
        """Validate JSON inputs without dispatch."""
        try:
            if not isinstance(arguments, Mapping) or any(
                not isinstance(key, str) for key in arguments
            ):
                raise TypeError("Expected an object with string keys")
            return self._arguments.model_validate_json(
                json.dumps(dict(arguments), allow_nan=False), strict=True
            )
        except Exception:
            pass
        raise ToolArgumentsError(f"Invalid arguments for '{self.name}'") from None

    async def _invoke_atomic(self) -> object:
        authorize_tool(ToolCallInfo(self.name, self.canonical_name))
        invocation_error = None

        async def invoke() -> object:
            nonlocal invocation_error
            try:
                return await self._call()
            except Exception as error:
                invocation_error = error
                raise

        try:
            return await run_tool(
                lambda: ToolCall(
                    self.name, self.canonical_name, {}, "extension", _atomic=True
                ),
                invoke,
            )
        except Exception as error:
            if error is not invocation_error:
                raise
            failure = ToolInvocationError.from_exception(
                f"Tool '{self.name}' failed", error
            )
        raise failure from None

    def _serialize(self, result: object) -> JSONValue:
        try:
            validated = self._returns.validate_python(result, strict=True)
            return cast(
                JSONValue,
                json.loads(self._returns.dump_json(validated, warnings="error")),
            )
        except Exception as error:
            failure = ToolInvocationError.from_exception(
                f"Invalid result from '{self.name}'", error
            )
        raise failure from None
