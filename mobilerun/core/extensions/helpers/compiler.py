"""Compile ordered tool descriptors from explicitly decorated extensions."""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence, Set
from contextlib import ExitStack
from dataclasses import replace
from typing import TYPE_CHECKING, Any, get_type_hints

from pydantic import ConfigDict, Field, TypeAdapter, create_model

from mobilerun.core.extensions.functions import (
    FunctionDeclaration,
    function_description,
    function_name,
    get_function_declaration,
)
from mobilerun.core.extensions.tool import Tool
from mobilerun.errors.tools import ToolCompilationError
from mobilerun.utils.redaction import mask_step_args

if TYPE_CHECKING:
    from mobilerun.core.extensions.base import Extension


def _sanitize_sensitive_schema(schema: dict[str, Any], names: frozenset[str]) -> None:
    """Remove sensitive examples, defaults and constraints from exposed schemas."""
    definitions = schema.get("$defs", {})
    visited: set[str] = set()

    def scrub(node: Any) -> None:
        if isinstance(node, dict):
            for key in ("default", "examples", "example", "const", "enum", "pattern"):
                node.pop(key, None)
            reference = node.get("$ref")
            if isinstance(reference, str) and reference.startswith("#/$defs/"):
                name = reference.removeprefix("#/$defs/")
                if name not in visited and name in definitions:
                    visited.add(name)
                    scrub(definitions[name])
            for child in node.values():
                scrub(child)
        elif isinstance(node, list):
            for child in node:
                scrub(child)

    for name in names:
        scrub(schema.get("properties", {}).get(name, {}))


def _build_tool(
    call: Callable[..., Awaitable[Any]],
    declaration: FunctionDeclaration,
    name: str,
    canonical_name: str,
    sensitive_parameters: frozenset[str],
    *,
    atomic: bool = False,
) -> Tool:
    fields: dict[str, Any] = {}
    annotations = get_type_hints(inspect.unwrap(call), include_extras=True)
    for key, parameter in inspect.signature(call).parameters.items():
        if parameter.kind not in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            raise TypeError("Tool parameters must be callable by keyword")
        default = (
            ... if parameter.default is inspect.Parameter.empty else parameter.default
        )
        fields[key] = (
            annotations[key],
            Field(default, repr=False) if key in sensitive_parameters else default,
        )
    arguments = create_model(
        name,
        __config__=ConfigDict(
            extra="forbid", hide_input_in_errors=True, validate_default=True
        ),
        **fields,
    )
    for key, model_field in arguments.model_fields.items():
        if key in sensitive_parameters and any(
            alias is not None
            for alias in (
                model_field.alias,
                model_field.validation_alias,
                model_field.serialization_alias,
            )
        ):
            raise TypeError("Sensitive tool parameters cannot use aliases")
    returns = TypeAdapter(annotations["return"])
    input_schema = arguments.model_json_schema()
    _sanitize_sensitive_schema(input_schema, sensitive_parameters)
    return Tool(
        name,
        canonical_name,
        declaration.description,
        input_schema,
        returns.json_schema(mode="serialization"),
        sensitive_parameters,
        arguments,
        returns,
        call,
        atomic,
    )


def _tools_for_function(
    bound: Callable[..., Awaitable[Any]],
    extension_name: str,
    declaration: FunctionDeclaration,
    expand_atomics: bool,
) -> Iterable[Tool]:
    canonical_name = f"{extension_name}.{declaration.name}"
    factory = declaration.to_atomic if expand_atomics else None
    issue = "Invalid atomic expansion" if factory is not None else "Invalid tool"
    try:
        parent = _build_tool(
            bound,
            declaration,
            canonical_name,
            canonical_name,
            declaration.sensitive_parameters,
        )
        if factory is None:
            return (parent,)
        aliases = factory(bound)
        if inspect.iscoroutine(aliases):
            aliases.close()
            raise TypeError("Atomic factories must be synchronous")
        if isinstance(aliases, (str, bytes, Mapping, Set)):
            raise TypeError("Atomic factories must return an ordered iterable")
        tools = []
        for alias in aliases:
            if (
                not inspect.iscoroutinefunction(alias)
                or inspect.signature(alias).parameters
            ):
                raise TypeError(
                    "Atomic tools must be async functions without parameters"
                )
            metadata = get_function_declaration(alias)
            if metadata is None:
                metadata = FunctionDeclaration(
                    function_name(alias), function_description(alias), None, frozenset()
                )
            if metadata.to_atomic is not None:
                raise TypeError("An atomic tool cannot expand recursively")
            name = f"{extension_name}.{metadata.name}"
            binding = getattr(alias, "__mobilerun_atomic_binding__", None)
            tool = _build_tool(
                alias if binding is None else binding[0],
                metadata,
                name,
                canonical_name,
                declaration.sensitive_parameters,
                atomic=True,
            )
            if binding is not None:
                arguments = binding[1]
                with ExitStack() as scope:
                    parent.validate_arguments(arguments, scope=scope)
                    values = {
                        key: "***" if key in parent.sensitive_parameters else value
                        for key, value in arguments.items()
                    }
                    bound_json = json.dumps(mask_step_args(values), allow_nan=False)
                tool = replace(tool, _bound_json=bound_json)
            tools.append(tool)
        return tools
    except Exception:
        pass
    raise ToolCompilationError(f"{issue} for '{canonical_name}'") from None


def compile_tools(
    extensions: Sequence[Extension], *, expand_atomics: bool = True
) -> tuple[Tool, ...]:
    """Compile in extension and declaration order; replay can use canonical names."""
    compiled: list[Tool] = []
    owners: dict[str, str] = {}
    canonical_owners: dict[str, str] = {}
    for extension in extensions:
        extension_name = extension.name
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", extension_name):
            raise ToolCompilationError("Invalid extension namespace")
        attributes: dict[str, object] = {}
        for cls in reversed(type(extension).__mro__):
            attributes.update(vars(cls))
        for attribute, method in attributes.items():
            if not inspect.isfunction(method):
                continue
            declaration = get_function_declaration(method)
            if declaration is None:
                continue
            bound = method.__get__(extension)
            owner = f"{type(extension).__qualname__}.{attribute}"
            canonical_name = f"{extension_name}.{declaration.name}"
            if canonical_name in canonical_owners:
                raise ToolCompilationError(
                    f"Duplicate tool '{canonical_name}' from {canonical_owners[canonical_name]} and {owner}"
                )
            canonical_owners[canonical_name] = owner
            for tool in _tools_for_function(
                bound, extension_name, declaration, expand_atomics
            ):
                if tool.name in owners:
                    raise ToolCompilationError(
                        f"Duplicate tool '{tool.name}' from {owners[tool.name]} and {owner}"
                    )
                owners[tool.name] = owner
                compiled.append(tool)
    return tuple(compiled)
