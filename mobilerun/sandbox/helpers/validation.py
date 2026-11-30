"""Round-trip typed inputs and sanitize validation errors for callers."""

import json
from collections.abc import Callable, Sequence
from typing import Any, TypeVar, get_args, get_origin

from pydantic import AliasChoices, AliasPath, BaseModel, ValidationError
from pydantic_core import ErrorType, InitErrorDetails, PydanticCustomError

from ..errors import SandboxDeclarationError
from ..models import JSON

T = TypeVar("T")
_BUILTIN_ERROR_CODES = frozenset(get_args(ErrorType))


def _write_alias(container: Any, path: Sequence[str | int], value: Any) -> None:
    key, *rest = path
    if isinstance(key, str) and isinstance(container, dict):
        pass
    elif isinstance(key, int) and key >= 0 and isinstance(container, list):
        if key >= len(container):
            container.extend([None] * (key + 1 - len(container)))
    else:
        raise ValueError("Unsupported or conflicting alias path")
    if not rest:
        container[key] = value
        return
    if isinstance(container, dict):
        child = container.get(key)
    else:
        child = container[key]
    if child is None:
        child = {} if isinstance(rest[0], str) else []
        container[key] = child
    _write_alias(child, rest, value)


def _validation_keys(value: Any, dumped: Any) -> Any:
    """Shape dumped model fields according to their validation aliases."""
    if isinstance(value, BaseModel) and isinstance(dumped, dict):
        fields = type(value).model_fields
        result = {key: entry for key, entry in dumped.items() if key not in fields}
        for name, field in fields.items():
            if name not in dumped:
                continue
            alias = field.validation_alias
            if isinstance(alias, AliasChoices):
                alias = alias.choices[0]
            path = (
                alias.path
                if isinstance(alias, AliasPath)
                else [name if alias is None else alias]
            )
            _write_alias(
                result, path, _validation_keys(getattr(value, name), dumped[name])
            )
        return result
    if (
        isinstance(value, (list, tuple))
        and isinstance(dumped, list)
        and len(value) == len(dumped)
    ):
        return [
            _validation_keys(child, entry)
            for child, entry in zip(value, dumped, strict=True)
        ]
    if isinstance(value, dict) and isinstance(dumped, dict):
        return {
            key: _validation_keys(value.get(key), entry)
            for key, entry in dumped.items()
        }
    return dumped


def _safe_location(
    model: Any, location: tuple[str | int, ...], *, extra_field: bool
) -> tuple[str | int, ...]:
    """Keep declared model fields and sequence indices; unknown path segments are data."""
    result: list[str | int] = []
    for part in location:
        origin, args = get_origin(model), get_args(model)
        safe: str | int = "<key>"
        child = None
        if (
            isinstance(model, type)
            and issubclass(model, BaseModel)
            and not model.__pydantic_root_model__
        ):
            # An alias path or ambiguous alias may point to a different shape.
            fields = model.model_fields
            if isinstance(part, str) and all(
                f.validation_alias is None or isinstance(f.validation_alias, str)
                for f in fields.values()
            ):
                matches = [
                    f
                    for name, f in fields.items()
                    if part in (name, f.validation_alias)
                ]
                if len(matches) == 1:
                    safe, child = part, matches[0].annotation
        elif origin is list and isinstance(part, int) and part >= 0:
            safe, child = part, args[0] if args else None
        elif origin is tuple and isinstance(part, int) and part >= 0:
            safe = part
            child = (
                args[0]
                if args[-1:] == (Ellipsis,)
                else args[part] if part < len(args) else None
            )
        elif origin is dict and len(args) == 2:
            child = args[1]
        result.append(safe)
        model = child
    if extra_field and result:
        result[-1] = "<key>"
    return tuple(result)


def validate_typed(validate: Callable[[Any], T], value: Any, model: Any) -> T:
    """Preserve validation locations and types, never values or validator messages."""
    try:
        return validate(value)
    except ValidationError as exc:
        errors: list[InitErrorDetails] = []
        for error in exc.errors(
            include_input=False, include_context=False, include_url=False
        ):
            code = error["type"] if error["type"] in _BUILTIN_ERROR_CODES else "invalid"
            errors.append(
                {
                    "type": PydanticCustomError(code, code),
                    "loc": _safe_location(
                        model,
                        error["loc"],
                        extra_field=error["type"] == "extra_forbidden",
                    ),
                    "input": None,
                }
            )
    # Raise outside the handler so the original exception is not retained as context.
    raise ValidationError.from_exception_data(
        "Sandbox validation", errors, hide_input=True
    )


def validation_payload(value: BaseModel) -> JSON:
    message = "Sandbox input could not round-trip through its model's JSON validation"
    try:
        payload = _validation_keys(
            value, value.model_dump(mode="json", by_alias=False, round_trip=True)
        )
        if isinstance(payload, dict):
            # Match the worker's JSON validation, including strict model types.
            rendered = json.dumps(payload, allow_nan=False)
            if type(value).model_validate_json(rendered) == value:
                return payload
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise SandboxDeclarationError(message) from None
    raise SandboxDeclarationError(message)
