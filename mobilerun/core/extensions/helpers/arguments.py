"""Build the input model shared by tool dispatch and recording."""

import inspect
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, get_type_hints

from pydantic import AliasChoices, BaseModel, ConfigDict, create_model


def argument_model(
    call: Callable[..., Awaitable[Any]],
    name: str,
    annotations: Mapping[str, Any] | None = None,
) -> type[BaseModel]:
    """Compile the model that validates the tool's JSON input."""
    if annotations is None:
        annotations = get_type_hints(inspect.unwrap(call), include_extras=True)
    fields: dict[str, Any] = {}
    for key, parameter in inspect.signature(call).parameters.items():
        if parameter.kind not in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            raise TypeError("Tool parameters must be callable by keyword")
        default = (
            ... if parameter.default is inspect.Parameter.empty else parameter.default
        )
        fields[key] = (annotations[key], default)
    return create_model(
        name,
        __config__=ConfigDict(
            extra="forbid", hide_input_in_errors=True, validate_default=True
        ),
        **fields,
    )


def wire_arguments(
    model: type[BaseModel], arguments: Mapping[str, object]
) -> dict[str, object]:
    """Use validation names, which can differ from serialization aliases."""
    wire: dict[str, object] = {}
    for name, value in arguments.items():
        alias = model.model_fields[name].validation_alias
        if isinstance(alias, AliasChoices):
            alias = next(
                (choice for choice in alias.choices if isinstance(choice, str)), None
            )
        wire[alias if isinstance(alias, str) else name] = value
    return wire
