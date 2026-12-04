"""Temporarily redact values supplied to sensitive tool parameters."""

from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import fields, is_dataclass
from enum import Enum

from pydantic import BaseModel

from mobilerun.utils.redaction import secret_scope


def _iter_sensitive_values(value: object) -> Iterator[str]:
    """Yield scalar strings from nested values, including mapping keys."""
    if isinstance(value, Enum):
        yield from _iter_sensitive_values(value.value)
    elif isinstance(value, BaseModel):
        yield from _iter_sensitive_values(value.model_dump())
    elif is_dataclass(value) and not isinstance(value, type):
        for item in fields(value):
            yield from _iter_sensitive_values(getattr(value, item.name))
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _iter_sensitive_values(key)
            yield from _iter_sensitive_values(item)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            yield from _iter_sensitive_values(item)
    elif value is not None:
        yield str(value)


def tool_secret_scope(
    arguments: Mapping[str, object], sensitive_parameters: frozenset[str]
) -> AbstractContextManager[object]:
    if not sensitive_parameters:
        return nullcontext()
    return secret_scope(
        *(
            value
            for key in sensitive_parameters
            if key in arguments
            for value in _iter_sensitive_values(arguments[key])
        )
    )
