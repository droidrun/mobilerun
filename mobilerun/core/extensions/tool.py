"""Validated tool invocation and its JSON schema descriptor."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, cast

from pydantic import BaseModel, TypeAdapter

from mobilerun.errors.tools import ToolArgumentsError, ToolInvocationError
from mobilerun.models.context import JSONValue
from mobilerun.models.tool_call import ToolCallInfo
from mobilerun.utils.tools.dispatch import authorize_tool
from mobilerun.utils.tools.redaction import tool_secret_scope


@dataclass(frozen=True)
class Tool:
    """A callable tool with JSON schemas and value-free call metadata."""

    name: str
    canonical_name: str
    description: str = field(repr=False)
    input_schema: dict[str, Any] = field(repr=False)
    output_schema: dict[str, Any] = field(repr=False)
    sensitive_parameters: frozenset[str]
    _arguments: type[BaseModel] = field(repr=False)
    _returns: TypeAdapter[Any] = field(repr=False)
    _call: Callable[..., Awaitable[Any]] = field(repr=False)
    _atomic: bool = field(repr=False)
    _bound_json: str | None = field(default=None, repr=False)

    @property
    def is_atomic(self) -> bool:
        """Whether this is an expanded alias, even if its name matches its parent."""
        return self._atomic

    @property
    def bound_arguments(self) -> Mapping[str, JSONValue] | None:
        """Read-only snapshot of validated, masked wire arguments for an alias."""
        return (
            None
            if self._bound_json is None
            else MappingProxyType(json.loads(self._bound_json))
        )

    async def invoke(self, arguments: Mapping[str, object]) -> JSONValue:
        """Validate JSON arguments, call once, and return a JSON-safe result."""
        with ExitStack() as scope:
            parsed = self.validate_arguments(arguments, scope=scope)
            return self._serialize(await self._invoke(parsed))

    def validate_arguments(
        self, arguments: Mapping[str, object], *, scope: ExitStack | None = None
    ) -> BaseModel:
        """Validate JSON inputs without dispatch and return their typed values.

        If supplied, keep input redaction active until the caller exits ``scope``.
        Sensitive fields are omitted from repr and str, but the model still
        contains their actual validated values; do not log it.
        """
        try:
            if not isinstance(arguments, Mapping) or any(
                not isinstance(key, str) for key in arguments
            ):
                raise TypeError("Expected an object with string keys")
            with ExitStack() if scope is None else nullcontext(scope) as stack:
                stack.enter_context(
                    tool_secret_scope(arguments, self.sensitive_parameters)
                )
                return self._arguments.model_validate_json(
                    json.dumps(dict(arguments), allow_nan=False), strict=True
                )
        except Exception:
            pass
        raise ToolArgumentsError(f"Invalid arguments for '{self.name}'") from None

    async def _invoke(self, parsed: BaseModel) -> object:
        if not self._atomic:
            return await self._call(**dict(parsed))
        authorize_tool(
            ToolCallInfo(self.name, self.canonical_name, self.sensitive_parameters)
        )
        try:
            return await self._call()
        except Exception:
            pass
        raise ToolInvocationError(f"Tool '{self.name}' failed") from None

    def _serialize(self, result: object) -> JSONValue:
        try:
            validated = self._returns.validate_python(result, strict=True)
            return cast(
                JSONValue,
                json.loads(self._returns.dump_json(validated, warnings="error")),
            )
        except Exception:
            pass
        raise ToolInvocationError(f"Invalid result from '{self.name}'") from None
